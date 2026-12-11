import asyncio
import multiprocessing
import random
import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from pr_agent.servers import github_polling


@pytest.fixture(autouse=True)
def allow_polling_repository(monkeypatch):
    monkeypatch.setattr(
        github_polling,
        "global_settings",
        SimpleNamespace(
            get=lambda key, default: ["owner/repo"] if key == "github.polling_repositories" else default
        ),
    )


@pytest.fixture
def workers(monkeypatch):
    created = []

    class FakeProcess:
        def __init__(self, target, args):
            self.target = target
            self.args = args
            self.pid = None
            self.alive = False
            self.closed = False
            self.joined = False
            created.append(self)

        def start(self):
            self.pid = len(created)
            self.alive = True
            assert sum(p.alive for p in created) <= 10

        def is_alive(self):
            assert not self.closed
            return self.alive

        def join(self, timeout):
            assert timeout == 0
            assert not self.alive
            self.joined = True

        def close(self):
            assert not self.alive
            self.closed = True

    # Replace the module reference, not multiprocessing.Process process-wide.
    monkeypatch.setattr(github_polling, "multiprocessing", SimpleNamespace(Process=FakeProcess))
    monkeypatch.setattr(github_polling, "get_logger", MagicMock())
    return created, FakeProcess


def _queue(size):
    return deque((time.sleep, (i,)) for i in range(size))


@pytest.mark.asyncio
async def test_start_queued_processes_respects_parallel_limit(workers):
    created, _ = workers
    active = []
    queue = _queue(12)
    await github_polling._start_queued_processes(queue, 10, active)
    assert len(created) == len(active) == 10
    assert all(process.alive for process in active)
    assert [process.args for process in active] == [(i,) for i in range(10)]
    assert not queue
    github_polling.get_logger().info.assert_not_called()


@pytest.mark.asyncio
async def test_next_batch_waits_without_dropping_accepted_work(workers, monkeypatch):
    created, _ = workers
    active = []
    await github_polling._start_queued_processes(_queue(10), 10, active)
    waiting = asyncio.Event()
    release = asyncio.Event()

    async def wait_for_capacity(delay):
        assert delay == 0.25
        waiting.set()
        await release.wait()

    monkeypatch.setattr(github_polling, "asyncio", SimpleNamespace(sleep=wait_for_capacity))
    queue = _queue(3)
    task = asyncio.create_task(github_polling._start_queued_processes(queue, 10, active))
    try:
        await asyncio.wait_for(waiting.wait(), 2)
        assert len(created) == 10
        assert len(queue) == 3
        github_polling.get_logger().info.assert_called_once_with(
            "Polling dispatch waiting for capacity: 10 workers active, 3 tasks queued"
        )
        for process in created[:3]:
            process.alive = False
        release.set()
        await asyncio.wait_for(task, 2)
        assert len(created) == 13
        assert len(active) == 10
        assert all(p.joined and p.closed for p in created[:3])
        assert not queue
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_capacity_wait_logs_once_per_batch(workers, monkeypatch):
    active = []
    await github_polling._start_queued_processes(_queue(10), 10, active)
    info = github_polling.get_logger().info
    info.assert_not_called()
    capacity_checks = 0

    async def release_capacity(delay):
        nonlocal capacity_checks
        assert delay == github_polling.POLLING_CAPACITY_CHECK_INTERVAL
        capacity_checks += 1
        if capacity_checks % 3 == 0:
            active[0].alive = False

    monkeypatch.setattr(github_polling, "asyncio", SimpleNamespace(sleep=release_capacity))
    for batch in range(2):
        await github_polling._start_queued_processes(_queue(2), 10, active)
        assert info.call_count == batch + 1
        info.assert_called_with("Polling dispatch waiting for capacity: 10 workers active, 2 tasks queued")
    assert capacity_checks == 12
    await github_polling._start_queued_processes(_queue(0), 10, active)
    assert info.call_count == 2


@pytest.mark.asyncio
async def test_cancelled_capacity_wait_does_not_start_or_discard_work(workers, monkeypatch):
    created, _ = workers
    active = []
    await github_polling._start_queued_processes(_queue(10), 10, active)
    entered = asyncio.Event()

    async def wait_for_capacity(delay):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(github_polling, "asyncio", SimpleNamespace(sleep=wait_for_capacity))
    queue = _queue(2)
    task = asyncio.create_task(github_polling._start_queued_processes(queue, 10, active))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            _ = await task
        assert len(created) == len(active) == 10
        assert len(queue) == 2
        github_polling.get_logger().error.assert_called_once_with(
            "Polling dispatch stopped with 2 tasks not dispatched"
        )
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("partial_start", [False, True])
async def test_start_failure_keeps_previous_workers_tracked(workers, monkeypatch, partial_start):
    created, process_type = workers
    start = process_type.start

    def fail_second(process):
        if len(created) == 2:
            if partial_start:
                start(process)
            raise OSError("Cannot start worker")
        start(process)

    monkeypatch.setattr(process_type, "start", fail_second)
    active = []
    queue = _queue(3)
    with pytest.raises(github_polling._PollingWorkerStartError, match="startup failed") as failure:
        await github_polling._start_queued_processes(queue, 10, active)
    assert isinstance(failure.value.__cause__, OSError)
    assert active == (created if partial_start else created[:1])
    assert created[0].alive
    assert created[1].closed is (not partial_start)
    expected_remaining = 1 if partial_start else 2
    assert len(queue) == expected_remaining
    github_polling.get_logger().error.assert_called_once_with(
        f"Polling dispatch stopped with {expected_remaining} tasks not dispatched"
    )
    assert len(created) == 2


@pytest.mark.asyncio
async def test_many_batches_keep_the_active_limit(workers, monkeypatch):
    created, _ = workers
    active = []
    rng = random.Random(42)
    accepted = 0

    async def complete_workers(delay):
        for process in active[:3]:
            process.alive = False

    monkeypatch.setattr(github_polling, "asyncio", SimpleNamespace(sleep=complete_workers))
    for _ in range(100):
        size = rng.randint(1, 12)
        accepted += min(size, 10)
        await github_polling._start_queued_processes(_queue(size), 10, active)
        assert len(active) <= 10
        for process in active[:rng.randint(0, len(active))]:
            process.alive = False
    assert len(created) == accepted
    for process in active:
        process.alive = False
    github_polling._reap_finished_processes(active)
    assert not active
    assert all(p.joined and p.closed for p in created)


@pytest.mark.asyncio
@pytest.mark.parametrize("idle_response", [304, 200, 500, OSError("poll failed")])
async def test_polling_loop_reaps_workers_on_idle_and_failed_polls(workers, monkeypatch, idle_response):
    created, _ = workers
    settings = SimpleNamespace(
        github=SimpleNamespace(deployment_type="user", user_token="test-token"), set=MagicMock()
    )
    monkeypatch.setattr(github_polling, "get_settings", lambda: settings)
    monkeypatch.setattr(
        github_polling,
        "get_git_provider",
        lambda: lambda: SimpleNamespace(get_user_id=lambda: "bot"),
    )
    monkeypatch.setattr(github_polling, "mark_notification_as_read", AsyncMock())
    monkeypatch.setattr(github_polling, "is_valid_notification", AsyncMock(return_value=(
        True, set(), {"id": 2}, "@bot /review", "https://example.test/pull/1", "@bot"
    )))
    finished = asyncio.Event()
    polls = 0
    sleeps = 0

    class Response:
        def __init__(self, status):
            self.status = status
            self.headers = {}

        async def __aenter__(self):
            if isinstance(self.status, Exception):
                raise self.status
            return self

        async def __aexit__(self, *args):
            pass

        async def json(self):
            return [{"id": "1"}] if polls == 1 else []

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def get(self, *args, **kwargs):
            nonlocal polls
            polls += 1
            return Response(200 if polls == 1 else idle_response)

    async def sleep(delay):
        nonlocal sleeps
        sleeps += 1
        if sleeps == 2:
            created[0].alive = False
        if sleeps == 3:
            finished.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(github_polling, "aiohttp", SimpleNamespace(ClientSession=Session))
    monkeypatch.setattr(github_polling, "asyncio", SimpleNamespace(sleep=sleep))
    task = asyncio.create_task(github_polling.polling_loop())
    try:
        await asyncio.wait_for(finished.wait(), 2)
        assert len(created) == 1
        assert created[0].joined and created[0].closed
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_polling_loop_keeps_drifted_notification_unread_for_unconditional_retry(monkeypatch):
    settings = SimpleNamespace(
        github=SimpleNamespace(deployment_type="user", user_token="test-token"), set=MagicMock()
    )
    monkeypatch.setattr(github_polling, "get_settings", lambda: settings)
    monkeypatch.setattr(
        github_polling,
        "get_git_provider",
        lambda: lambda: SimpleNamespace(get_user_id=lambda: "bot"),
    )
    mark_read = AsyncMock()
    monkeypatch.setattr(github_polling, "mark_notification_as_read", mark_read)
    monkeypatch.setattr(
        github_polling,
        "is_valid_notification",
        AsyncMock(side_effect=[
            (False, set(), github_polling._RETRY_POLLING_NOTIFICATION),
            (False, set()),
        ]),
    )
    notification = {"id": "1"}
    requests = []
    finished = asyncio.Event()

    class Session:
        status = 200
        headers = {"Last-Modified": "retry-test"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def get(self, *args, **kwargs):
            requests.append(kwargs)
            return self

        async def json(self):
            return [notification]

    async def sleep(_delay):
        if len(requests) >= 2:
            finished.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(github_polling, "aiohttp", SimpleNamespace(ClientSession=Session))
    monkeypatch.setattr(github_polling, "asyncio", SimpleNamespace(sleep=sleep))
    task = asyncio.create_task(github_polling.polling_loop())
    try:
        await asyncio.wait_for(finished.wait(), 2)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    mark_read.assert_awaited_once()
    assert mark_read.await_args.args[1] == notification
    assert len(requests) == 2
    assert "If-Modified-Since" not in requests[1]["headers"]


@pytest.mark.asyncio
async def test_polling_loop_keeps_notification_unread_when_drift_retry_times_out(monkeypatch):
    settings = SimpleNamespace(
        github=SimpleNamespace(deployment_type="user", user_token="test-token"), set=MagicMock()
    )
    monkeypatch.setattr(github_polling, "get_settings", lambda: settings)
    monkeypatch.setattr(
        github_polling,
        "get_git_provider",
        lambda: lambda: SimpleNamespace(get_user_id=lambda: "bot"),
    )
    mark_read = AsyncMock()
    monkeypatch.setattr(github_polling, "mark_notification_as_read", mark_read)
    scan_calls = 0

    async def scan(*args, **kwargs):
        nonlocal scan_calls
        scan_calls += 1
        if scan_calls == 1:
            return None
        raise TimeoutError("retry deadline exhausted")

    monkeypatch.setattr(github_polling, "_fetch_comment_history_scan", scan)
    notification = {
        "id": "1",
        "reason": "mention",
        "repository": {"full_name": "owner/repo"},
        "subject": {
            "type": "PullRequest",
            "url": "https://example.test/repos/owner/repo/pulls/1",
            "latest_comment_url": "https://example.test/latest",
        },
    }
    notification_requests = []
    finished = asyncio.Event()

    class Response:
        status = 200

        def __init__(self, body, headers=None):
            self.body = body
            self.headers = headers or {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def json(self, **kwargs):
            return self.body

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def get(self, url, **kwargs):
            if url == github_polling._notifications_url():
                notification_requests.append(kwargs)
                return Response([notification], {"Last-Modified": "unchanged"})
            assert url == notification["subject"]["latest_comment_url"]
            return Response({"id": 99, "body": "Other discussion", "user": {"login": "human"}})

    async def sleep(_delay):
        if notification_requests:
            finished.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(github_polling, "aiohttp", SimpleNamespace(ClientSession=Session))
    monkeypatch.setattr(
        github_polling,
        "asyncio",
        SimpleNamespace(
            sleep=sleep,
            get_running_loop=asyncio.get_running_loop,
            TimeoutError=asyncio.TimeoutError,
        ),
    )
    task = asyncio.create_task(github_polling.polling_loop())
    try:
        await asyncio.wait_for(finished.wait(), 2)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert scan_calls == 2
    assert len(notification_requests) == 1
    mark_read.assert_not_awaited()


@pytest.mark.parametrize(("comment_body", "expected_request"), [
    ("@bot /review", "/review"),
    ("No mention", None),
    ("@BoT /review", "/review"),
    ("@BoT incidental @bot review", "review"),
    ('@bot "/ask" Why is @bot /review failing?', '"/ask" Why is @bot /review failing?'),
    ("@bot \u00a0review then @bot /ask", "review then @bot /ask"),
    ("CC @BoT-helper then @bot /review", "/review"),
    ("@BoT unrelated text @bot /review", "/review"),
    ('@bot "/ask" Why does @bot /review fail?', '"/ask" Why does @bot /review fail?'),
    ("ops@bot.io reference then @bot /review", "/review"),
    ("@BoT unrelated text @bOt /review", "/review"),
    ("@BoT unrelated text @BoT /review", "/review"),
    ("CC @BoT-helper then @BoT /review", "/review"),
    ("CC @bot-helper then @bot /review", "/review"),
    ('@BoT /ask "Why does @bOt appear here?"', '/ask "Why does @bOt appear here?"'),
    ("@bot /ask Why does @bot appear here?", "/ask Why does @bot appear here?"),
    ('@bot /ask "Why does @bot appear here?"', '/ask "Why does @bot appear here?"'),
], ids=["valid-command", "invalid-notification", "mixed-case-mention",
     "legacy-exact-case-bare-command", "quoted-action", "unicode-leading-space", "longer-name-prefix",
     "incidental-mention", "quoted-command", "email-before-mention",
     "later-mixed-case-command", "later-identical-case-command",
     "longer-name-same-case", "longer-name-lowercase", "mixed-case-repeated-mention",
     "repeated-mention", "quoted-repeated-mention"])
@pytest.mark.asyncio
async def test_polling_loop_rolls_back_validation_ids_when_mark_read_fails(monkeypatch, comment_body, expected_request):
    valid_command = expected_request is not None
    settings = SimpleNamespace(
        github=SimpleNamespace(deployment_type="user", user_token="test-token"), set=MagicMock()
    )
    monkeypatch.setattr(github_polling, "get_settings", lambda: settings)
    monkeypatch.setattr(
        github_polling,
        "get_git_provider",
        lambda: lambda: SimpleNamespace(get_user_id=lambda: "bot"),
    )
    monkeypatch.setattr(github_polling, "get_logger", MagicMock())
    # Thread IDs are strings even when their digits match numeric comment IDs.
    preexisting_notification = {"id": "100"}
    pr_url = "https://api.github.com/repos/owner/repo/pulls/1"
    latest_url = "https://api.github.com/repos/owner/repo/pulls/comments/100"
    notification = {
        "id": "99", "reason": "mention",
        "repository": {"full_name": "owner/repo"},
        "subject": {"type": "PullRequest", "url": pr_url, "latest_comment_url": latest_url},
    }
    comment = {"id": 99, "body": comment_body, "user": {"login": "human"}}
    latest_comment = {"id": 100, "body": "Other discussion", "user": {"login": "human"}, "pull_request_review_id": 42}
    expected_comment_ids = {99, 100} if valid_command else {100}
    large_preexisting_ids = set(range(10_000, 20_000))
    handled_at_validation = []
    handled_references = []
    added_at_validation = []
    real_validate = github_polling.is_valid_notification
    monkeypatch.setattr(
        github_polling, "_fetch_comment_history", AsyncMock(return_value=[comment, latest_comment])
    )

    class NonCopyingSet(set):
        def copy(self):
            raise AssertionError("polling must not copy the full handled-ID history")

    monkeypatch.setattr(github_polling, "set", NonCopyingSet, raising=False)

    async def validate(
        _notification, _headers, handled_ids, _session, _user_id, added_handled_ids=None
    ):
        if _notification is preexisting_notification:
            handled_ids.update(large_preexisting_ids)
            return False, handled_ids
        handled_at_validation.append((len(handled_ids), large_preexisting_ids <= handled_ids))
        handled_references.append(handled_ids)
        assert comment["id"] not in handled_ids
        assert latest_comment["id"] not in handled_ids
        result = await real_validate(_notification, _headers, handled_ids, _session, _user_id, added_handled_ids)
        added_at_validation.append(set(added_handled_ids))
        return result

    monkeypatch.setattr(github_polling, "is_valid_notification", validate)
    mark_attempts = 0

    async def mark_read(_headers, _notification, _session):
        nonlocal mark_attempts
        mark_attempts += 1
        if mark_attempts == 2:
            raise RuntimeError("temporary PATCH failure")

    monkeypatch.setattr(github_polling, "mark_notification_as_read", mark_read)
    requests = []
    dispatched = []
    finished = asyncio.Event()

    class Response:
        status = 200
        headers = {"Last-Modified": "unchanged-notification"}

        def __init__(self, notifications):
            self.notifications = notifications

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def json(self):
            return self.notifications

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def get(self, url, **kwargs):
            if url == latest_url:
                return Response(latest_comment)
            assert url == github_polling._notifications_url()
            requests.append(kwargs)
            notifications = [preexisting_notification, notification] if len(requests) == 1 else [notification]
            return Response(notifications)

    async def start_queued(task_queue, _limit, _active_processes):
        dispatched.extend(task_queue)
        finished.set()

    async def sleep(_delay):
        if len(requests) >= 2:
            if not valid_command:
                finished.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(github_polling, "_start_queued_processes", start_queued)
    monkeypatch.setattr(github_polling, "aiohttp", SimpleNamespace(ClientSession=Session))
    monkeypatch.setattr(github_polling, "asyncio", SimpleNamespace(sleep=sleep))
    task = asyncio.create_task(github_polling.polling_loop())
    try:
        await asyncio.wait_for(finished.wait(), 2)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert handled_at_validation == [(len(large_preexisting_ids), True)] * 2
    assert added_at_validation == [expected_comment_ids] * 2
    assert mark_attempts == 3
    assert len(requests) == 2
    assert "If-Modified-Since" not in requests[1]["headers"]
    expected_args = (pr_url, expected_request, 99, False)
    expected_dispatch = [(github_polling.process_comment_sync, expected_args)] if valid_command else []
    assert dispatched == expected_dispatch
    assert large_preexisting_ids <= handled_references[-1]
    assert expected_comment_ids <= handled_references[-1]
    assert {preexisting_notification["id"], notification["id"]}.isdisjoint(handled_references[-1])


@pytest.mark.asyncio
async def test_reap_real_spawned_worker(monkeypatch):
    ctx = multiprocessing.get_context("spawn")
    monkeypatch.setattr(github_polling, "multiprocessing", SimpleNamespace(Process=ctx.Process))
    active = []
    await github_polling._start_queued_processes(deque([(time.sleep, (0,))]), 1, active)
    process = active[0]
    try:
        await asyncio.to_thread(process.join, 5)
        assert not process.is_alive()
        github_polling._reap_finished_processes(active)
        assert not active
        with pytest.raises(ValueError, match="closed"):
            process.is_alive()
    finally:
        if active:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
            process.close()


@pytest.mark.asyncio
async def test_polling_loop_shares_capacity_between_batches(workers, monkeypatch):
    created, _ = workers
    settings = SimpleNamespace(
        github=SimpleNamespace(deployment_type="user", user_token="test-token"), set=MagicMock()
    )
    monkeypatch.setattr(github_polling, "get_settings", lambda: settings)
    monkeypatch.setattr(
        github_polling,
        "get_git_provider",
        lambda: lambda: SimpleNamespace(get_user_id=lambda: "bot"),
    )
    monkeypatch.setattr(github_polling, "mark_notification_as_read", AsyncMock())
    monkeypatch.setattr(github_polling, "is_valid_notification", AsyncMock(return_value=(
        True, set(), {"id": 2}, "@bot /review", "https://example.test/pull/1", "@bot"
    )))
    waiting = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    polls = 0

    class Session:
        status = 200
        headers = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def get(self, *args, **kwargs):
            nonlocal polls
            polls += 1
            return self

        async def json(self):
            return [{"id": str(i)} for i in range(10 if polls == 1 else 2)]

    async def sleep(delay):
        if delay == 0.25:
            waiting.set()
            await release.wait()
        elif polls == 2:
            finished.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(github_polling, "aiohttp", SimpleNamespace(ClientSession=Session))
    monkeypatch.setattr(github_polling, "asyncio", SimpleNamespace(sleep=sleep))
    task = asyncio.create_task(github_polling.polling_loop())
    try:
        await asyncio.wait_for(waiting.wait(), 2)
        assert len(created) == 10
        assert polls == 2
        for process in created[:2]:
            process.alive = False
        release.set()
        await asyncio.wait_for(finished.wait(), 2)
        assert len(created) == 12
        assert sum(process.alive for process in created) == 10
    finally:
        task.cancel()
        result, = await asyncio.gather(task, return_exceptions=True)
    assert isinstance(result, asyncio.CancelledError)


@pytest.mark.asyncio
async def test_polling_loop_preserves_queued_work_when_mark_read_fails(workers, monkeypatch):
    created, _ = workers
    settings = SimpleNamespace(
        github=SimpleNamespace(deployment_type="user", user_token="test-token"), set=MagicMock()
    )
    monkeypatch.setattr(github_polling, "get_settings", lambda: settings)
    monkeypatch.setattr(
        github_polling, "get_git_provider", lambda: lambda: SimpleNamespace(get_user_id=lambda: "bot")
    )
    requests = []
    marked = set()
    mark_attempts = []
    worker_counts_at_mark = []
    pr_url = "https://api.github.com/repos/owner/repo/pulls"

    class Session:
        headers = {"Last-Modified": "unchanged-notifications"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def get(self, url, **kwargs):
            self.status = 200
            if url == github_polling._notifications_url():
                requests.append(kwargs)
                self.body = [
                    {
                        "id": str(number), "reason": "mention", "repository": {"full_name": "owner/repo"},
                        "subject": {
                            "type": "PullRequest", "url": f"{pr_url}/{number}",
                            "latest_comment_url": (
                                f"https://api.github.com/repos/owner/repo/"
                                f"{'pulls' if number == 2 else 'issues'}/comments/{100 + number}"
                            ),
                        },
                    }
                    for number in (1, 2, 3) if number not in marked
                ]
            else:
                self.body = {
                    "id": int(url.rsplit("/", 1)[1]), "body": "@bot /review", "user": {"login": "human"}
                }
                if "/pulls/comments/" in url:
                    self.body["pull_request_review_id"] = 42
            return self

        def patch(self, url, **kwargs):
            number = int(url.rsplit("/", 1)[1])
            mark_attempts.append(number)
            worker_counts_at_mark.append(sum(process.pid is not None for process in created))
            if mark_attempts == [1, 2]:
                raise ConnectionError("temporary PATCH failure")
            marked.add(number)
            self.status = 205
            return self

        async def json(self):
            return self.body

    sleep = AsyncMock(side_effect=[None, None, None, asyncio.CancelledError])
    monkeypatch.setattr(github_polling, "aiohttp", SimpleNamespace(ClientSession=Session))
    monkeypatch.setattr(github_polling, "asyncio", SimpleNamespace(sleep=sleep))
    with pytest.raises(asyncio.CancelledError):
        await github_polling.polling_loop()

    assert [process.args for process in created] == [
        (f"{pr_url}/{number}", "/review", 100 + number, number == 2) for number in (1, 2, 3)
    ]
    assert all(process.target is github_polling.process_comment_sync for process in created)
    assert all(process.pid is not None for process in created)
    assert mark_attempts == [1, 2, 2, 3]
    assert worker_counts_at_mark == [0, 0, 1, 1]
    assert "If-Modified-Since" not in requests[1]["headers"]
    assert requests[2]["headers"]["If-Modified-Since"] == "unchanged-notifications"


@pytest.mark.asyncio
async def test_polling_loop_logs_accepted_work_cancelled_before_dispatch(workers, monkeypatch):
    created, _ = workers
    settings = SimpleNamespace(
        github=SimpleNamespace(deployment_type="user", user_token="test-token"), set=MagicMock()
    )
    monkeypatch.setattr(github_polling, "get_settings", lambda: settings)
    monkeypatch.setattr(
        github_polling,
        "get_git_provider",
        lambda: lambda: SimpleNamespace(get_user_id=lambda: "bot"),
    )
    monkeypatch.setattr(github_polling, "mark_notification_as_read", AsyncMock())
    entered_second = asyncio.Event()
    validation_calls = 0

    async def validate(*args, **kwargs):
        nonlocal validation_calls
        validation_calls += 1
        if validation_calls == 1:
            return True, set(), {"id": 2}, "@bot /review", "https://example.test/pull/1", "@bot"
        entered_second.set()
        await asyncio.Event().wait()
        raise AssertionError("Second validation should remain blocked")

    monkeypatch.setattr(github_polling, "is_valid_notification", validate)

    class Session:
        status = 200
        headers = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def get(self, *args, **kwargs):
            return self

        async def json(self):
            return [{"id": "1"}, {"id": "2"}]

    async def sleep(delay):
        await asyncio.sleep(0)

    monkeypatch.setattr(github_polling, "aiohttp", SimpleNamespace(ClientSession=Session))
    monkeypatch.setattr(github_polling, "asyncio", SimpleNamespace(sleep=sleep))
    task = asyncio.create_task(github_polling.polling_loop())
    await asyncio.wait_for(entered_second.wait(), 2)
    task.cancel()
    result, = await asyncio.gather(task, return_exceptions=True)

    assert isinstance(result, asyncio.CancelledError)
    assert not created
    github_polling.get_logger().error.assert_any_call(
        "Polling dispatch stopped with 1 tasks not dispatched"
    )


@pytest.mark.asyncio
async def test_polling_loop_stops_after_worker_start_failure(workers, monkeypatch):
    _, process_type = workers
    settings = SimpleNamespace(
        github=SimpleNamespace(deployment_type="user", user_token="test-token"), set=MagicMock()
    )
    monkeypatch.setattr(github_polling, "get_settings", lambda: settings)
    monkeypatch.setattr(
        github_polling,
        "get_git_provider",
        lambda: lambda: SimpleNamespace(get_user_id=lambda: "bot"),
    )
    monkeypatch.setattr(github_polling, "mark_notification_as_read", AsyncMock())
    monkeypatch.setattr(github_polling, "is_valid_notification", AsyncMock(return_value=(
        True, set(), {"id": 2}, "@bot /review", "https://example.test/pull/1", "@bot"
    )))
    start = MagicMock(side_effect=OSError("Cannot start worker"))
    monkeypatch.setattr(process_type, "start", start)

    class Session:
        status = 200
        headers = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def get(self, *args, **kwargs):
            return self

        async def json(self):
            return [{"id": "1"}]

    async def sleep(delay):
        await asyncio.sleep(0)

    monkeypatch.setattr(github_polling, "aiohttp", SimpleNamespace(ClientSession=Session))
    monkeypatch.setattr(github_polling, "asyncio", SimpleNamespace(sleep=sleep))
    with pytest.raises(github_polling._PollingWorkerStartError, match="startup failed"):
        await asyncio.wait_for(github_polling.polling_loop(), timeout=2)
    start.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(("latest_body", "older_body", "expected_mention"), [
    ("@bot /review", None, "@bot"),
    ("@BoT /review", None, "@BoT"),
    ("@BoT /review\u00a0", None, "@BoT"),
    ("@BoT /review\u00a0\t", None, "@BoT"),
    ("@BoT \"/ask\"\u00a0", None, "@BoT"),
    ("@BoT", None, None),
    ("@BoT just a mention", None, None),
    ("@BoT /unknown", None, None),
    ("@BoT just a mention", "@bot /review", "@bot"),
    ("@BoT incidental @bot review", None, "@bot"),
    ('@bot "/ask" Why is @bot /review failing?', None, "@bot"),
    ("@bot \u00a0review then @bot /ask", None, "@bot"),
    ("CC @BoT-helper then @bot /review", None, "@bot"),
    ("@BoT unrelated text @bot /review", None, "@bot"),
    ('@bot "/ask" Why does @bot /review fail?', None, "@bot"),
    ("ops@bot.io reference then @bot /review", None, "@bot"),
    ("@BoT unrelated text @bOt /review", None, "@bOt"),
    ("@BoT unrelated text @BoT /review", None, "@BoT"),
    ("CC @BoT-helper then @BoT /review", None, "@BoT"),
    ("CC @bot-helper then @bot /review", None, "@bot"),
    ("CC @BoT-helper", "@bot /review", "@bot"),
])
async def test_latest_comment_dispatches_case_insensitive_mention(
    monkeypatch, latest_body, older_body, expected_mention
):
    pr_url = "https://api.github.com/repos/owner/repo/pulls/1"
    latest_url = "https://api.github.com/repos/owner/repo/issues/comments/42"
    notification = {
        "reason": "mention",
        "repository": {"full_name": "owner/repo"},
        "subject": {"type": "PullRequest", "url": pr_url, "latest_comment_url": latest_url},
    }
    latest = {"id": 42, "body": latest_body, "user": {"login": "human"}}
    older = {"id": 41, "body": older_body, "user": {"login": "human"}} if older_body else None

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def json(self):
            return latest

    class Session:
        def get(self, url, headers):
            assert url == latest_url
            return Response()

    history = AsyncMock(return_value=[older, latest] if older else [])
    monkeypatch.setattr(github_polling, "_fetch_comment_history", history)
    result = await github_polling.is_valid_notification(notification, {}, set(), Session(), "bot")

    if expected_mention is None:
        assert result[0] is False
        history.assert_awaited_once()
        return

    assert result[0] is True
    assert result[3].startswith(expected_mention)
    assert result[3] in (older_body or latest_body)
    assert result[5] == expected_mention
    if '"/ask"\u00a0' in latest_body:
        expected_command = '"/ask"'
    elif '"/ask" Why is' in latest_body:
        expected_command = '"/ask" Why is @bot /review failing?'
    elif '"/ask" Why does' in latest_body:
        expected_command = '"/ask" Why does @bot /review fail?'
    elif "@BoT incidental @bot review" in latest_body:
        expected_command = "review"
    elif "\u00a0review" in latest_body:
        expected_command = "review then @bot /ask"
    else:
        expected_command = "/review"
    assert result[3].split(result[5], 1)[1].strip() == expected_command
    if older:
        history.assert_awaited_once()
    else:
        history.assert_not_awaited()


def test_mention_matcher_skips_email_addresses():
    import re

    pattern = re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])", re.IGNORECASE | re.ASCII
    )
    assert github_polling._find_command_mention("ops@bot.io /review", pattern, "@bot") is None


def test_mention_matcher_avoids_copying_every_long_comment_suffix():
    import re

    pattern = re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])", re.IGNORECASE | re.ASCII
    )
    comment = ("@BoT unrelated " * 1000) + "@bot /review"
    match = github_polling._find_command_mention(comment, pattern, "@bot")
    assert match is not None
    assert comment[match.start():] == "@bot /review"


def test_mention_scanner_keeps_prior_bare_command_behavior():
    pattern = github_polling.re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])",
        github_polling.re.IGNORECASE | github_polling.re.ASCII,
    )
    # An incidental earlier canonical mention prevented this from executing before.
    body = "@bot wrote notes, then @bot review fewer things"
    match = github_polling._find_command_mention(body, pattern, "@bot")
    assert body[match.start():] == body

    # Previously the first exact-case mention was the later one; retain that behavior.
    body = "@BoT wrote notes, then @bot review changes"
    match = github_polling._find_command_mention(body, pattern, "@bot")
    assert body[match.start():] == "@bot review changes"


def test_mention_scanner_handles_repeated_noncommand_mentions():
    pattern = github_polling.re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])",
        github_polling.re.IGNORECASE | github_polling.re.ASCII,
    )
    for repeated in ("@BoT." * 2000, "@BoT\\ " * 2000):
        body = repeated + "@BoT /review"
        match = github_polling._find_command_mention(body, pattern, "@bot")
        assert match is not None
        assert body[match.start():] == "@BoT /review"


@pytest.mark.parametrize(("first_action", "expect_second"), [
    ("/" * 39 + "ask", False),
    ("/" * 37 + "askX", True),
    ('""' * 40 + "/ask", False),
    ("/similar_issue" + '""' * 20 + "X", True),
    ('"' + r"\\/" * 80 + 'review"', True),
])
def test_mention_scanner_parses_complete_first_token(first_action, expect_second):
    pattern = github_polling.re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])",
        github_polling.re.IGNORECASE | github_polling.re.ASCII,
    )
    body = "@BoT " + first_action + " Explain this @bOt /review"
    match = github_polling._find_command_mention(body, pattern, "@bot")
    assert match is not None
    assert (match.start() != 0) is expect_second


def test_mixed_case_mention_without_command_is_not_actionable():
    pattern = github_polling.re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])",
        github_polling.re.IGNORECASE | github_polling.re.ASCII,
    )
    for comment in ("@BoT", "@BoT please take a look", "@BoT /unknown"):
        assert github_polling._find_command_mention(comment, pattern, "@bot") is None

    # Exact-case bare mentions keep their prior fallback behavior.
    assert github_polling._find_command_mention("@bot hello", pattern, "@bot") is not None


@pytest.mark.parametrize("action", [
    "/" * 40 + "ask",
    "/" * 400 + "ask",
    '"' + "/" * 400 + 'ask"',
    r"\/" * 400 + "ask",
])
def test_mention_scanner_preserves_long_slash_prefix_commands(action):
    pattern = github_polling.re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])",
        github_polling.re.IGNORECASE | github_polling.re.ASCII,
    )
    body = "@BoT " + action + " Why? @bOt /review"
    match = github_polling._find_command_mention(body, pattern, "@bot")
    assert match is not None
    assert match.start() == 0


@pytest.mark.parametrize("repeated", [
    "@BoT/" * 50,
    "@BoT/" * 500,
    "@BoT\\/" * 500,
])
def test_mention_scanner_does_not_lose_later_command_after_overlapping_tokens(repeated):
    pattern = github_polling.re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])",
        github_polling.re.IGNORECASE | github_polling.re.ASCII,
    )
    body = repeated + " @BoT /review"
    match = github_polling._find_command_mention(body, pattern, "@bot")
    assert match is not None
    assert body[match.start():] == "@BoT /review"


def test_mention_scanner_prefers_earlier_action_when_both_are_valid():
    pattern = github_polling.re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])",
        github_polling.re.IGNORECASE | github_polling.re.ASCII,
    )
    body = "@BoT /ask Why? Then @BoT /review"
    match = github_polling._find_command_mention(body, pattern, "@bot")
    assert match is not None
    assert match.start() == 0


@pytest.mark.parametrize("first_mention", ["@bot", "@BoT"])
def test_mention_scanner_keeps_first_command_when_arguments_contain_mentions(first_mention):
    pattern = github_polling.re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])",
        github_polling.re.IGNORECASE | github_polling.re.ASCII,
    )
    body = first_mention + ' /ask Explain "' + "@BoT/" * 20 + '" then @BoT /review'
    match = github_polling._find_command_mention(body, pattern, "@bot")
    assert match is not None
    assert match.start() == 0


@pytest.mark.parametrize("body", [
    "@BoT /review\u00a0",
    "@BoT /review\u00a0\t",
    '@BoT "/ask"\u00a0',
])
def test_mention_scanner_trims_trailing_request_whitespace(body):
    pattern = github_polling.re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])",
        github_polling.re.IGNORECASE | github_polling.re.ASCII,
    )
    mention = github_polling._find_command_mention(body, pattern, "@bot")
    assert mention is not None
    assert mention.start() == 0


@pytest.mark.asyncio
async def test_polling_ignores_own_login_with_different_capitalization(monkeypatch):
    pr_url = "https://api.github.com/repos/owner/repo/pulls/1"
    latest_url = "https://api.github.com/repos/owner/repo/issues/comments/42"
    notification = {
        "reason": "mention",
        "repository": {"full_name": "owner/repo"},
        "subject": {"type": "PullRequest", "url": pr_url, "latest_comment_url": latest_url},
    }
    latest = {"id": 42, "body": "@BoT /review", "user": {"login": "BOT"}}
    older = {"id": 41, "body": "@BoT /ask", "user": {"login": "BoT"}}

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def json(self):
            return latest

    class Session:
        def get(self, url, headers):
            assert url == latest_url
            return Response()

    history = AsyncMock(return_value=[older, latest])
    monkeypatch.setattr(github_polling, "_fetch_comment_history", history)
    result = await github_polling.is_valid_notification(notification, {}, set(), Session(), "bot")

    assert result[0] is False
    history.assert_awaited_once()


@pytest.mark.parametrize("count", [50, 120, 500])
def test_mention_scanner_keeps_command_before_trailing_glued_mentions(count):
    pattern = github_polling.re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])",
        github_polling.re.IGNORECASE | github_polling.re.ASCII,
    )
    body = "@BoT unrelated text @BoT /review " + "@BoT/" * count
    match = github_polling._find_command_mention(body, pattern, "@bot")
    assert match is not None
    assert body[match.start():].startswith("@BoT /review ")


@pytest.mark.parametrize("count", [50, 500])
def test_mention_scanner_keeps_command_after_leading_glued_mentions(count):
    pattern = github_polling.re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])",
        github_polling.re.IGNORECASE | github_polling.re.ASCII,
    )
    body = "@BoT/" * count + " @BoT /review"
    match = github_polling._find_command_mention(body, pattern, "@bot")
    assert match is not None
    assert body[match.start():] == "@BoT /review"


@pytest.mark.parametrize(("repeated", "command"), [
    ('@BoT""', "/review"),
    ('@BoT/""', "/review"),
    ('@BoT"review"', "/ask"),
    ('@BoT" "', "/review"),
    ('@BoT"x y"', "/ask"),
])
@pytest.mark.parametrize("count", [50, 500])
def test_mention_scanner_skips_glued_quoted_mentions(repeated, command, count):
    pattern = github_polling.re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])",
        github_polling.re.IGNORECASE | github_polling.re.ASCII,
    )
    body = repeated * count + " @BoT " + command
    match = github_polling._find_command_mention(body, pattern, "@bot")
    assert match is not None
    assert body[match.start():] == "@BoT " + command


def test_exact_case_first_mention_keeps_legacy_precedence():
    pattern = github_polling.re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])",
        github_polling.re.IGNORECASE | github_polling.re.ASCII,
    )
    for later in ("@bot /review", "@BoT /review"):
        body = "@bot commented here; later " + later
        match = github_polling._find_command_mention(body, pattern, "@bot")
        assert match is not None
        assert match.start() == 0

    # A later exact-case mention retains its pre-change precedence.
    body = "@BoT /review Why? @bot unrelated"
    match = github_polling._find_command_mention(body, pattern, "@bot")
    assert match is not None
    assert body[match.start():] == "@bot unrelated"


def test_mixed_case_later_bare_word_does_not_trigger_command():
    pattern = github_polling.re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])",
        github_polling.re.IGNORECASE | github_polling.re.ASCII,
    )
    body = "@BoT unrelated text\n@bOt review"
    assert github_polling._find_command_mention(body, pattern, "@bot") is None
    explicit = body.replace("@bOt review", "@bOt /review")
    match = github_polling._find_command_mention(explicit, pattern, "@bot")
    assert match is not None
    assert explicit[match.start():] == "@bOt /review"


@pytest.mark.parametrize("body", [
    "@BoT /review#please",
    "@BoT #note\n/review",
])
def test_mixed_case_mentions_follow_dispatcher_comment_rules(body):
    pattern = github_polling.re.compile(
        r"(?<![a-z0-9_-])@bot(?![a-z0-9_-])",
        github_polling.re.IGNORECASE | github_polling.re.ASCII,
    )
    assert github_polling._find_command_mention(body, pattern, "@bot") is None
