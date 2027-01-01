from unittest import TestCase
from unittest.mock import Mock

from pr_agent.algo.bitbucket_review import resolve_thread, review_threads, revision


def opener(author="bot", resolver=None):
    return {
        "id": 42, "inline": {"path": "a.py", "to": 2}, "user": {"account_id": author},
        "content": {"raw": "finding"},
        "resolution": {"user": {"account_id": resolver}} if resolver is not None else None,
    }


class TestReviewThreads(TestCase):
    def setUp(self):
        self.pair = ("head", "base")
        self.read = Mock(return_value=review_threads([opener()], "bot")[42])
        self.fresh = Mock(return_value=self.pair)
        self.post = Mock()
        self.post.return_value.status_code = 200
        self.post.return_value.json.return_value = {"user": {"account_id": "bot"}}
        self.closed = review_threads([opener(resolver="bot")], "bot")[42]

    def resolve(self):
        return resolve_thread(42, self.pair, self.fresh, self.read, self.post, "bot")

    def test_confirmed_write_then_duplicate(self):
        self.read.side_effect = [self.read.return_value, self.closed, self.closed]
        self.assertTrue(self.resolve())
        self.assertFalse(self.resolve())
        self.post.assert_called_once_with(42)

    def test_foreign_missing_and_ambiguous_identities(self):
        for author in ("human", "", None):
            self.assertFalse(review_threads([opener(author)], "bot"))
        with self.assertRaises(ValueError):
            review_threads([opener()], "")
        with self.assertRaises(ValueError):
            review_threads([opener(), opener()], "bot")

    def test_human_dismissal_unknown_and_replies(self):
        for resolver, expected in (("human", "resolved"), ("", "unknown")):
            self.read.return_value = review_threads([opener(resolver=resolver)], "bot")[42]
            self.assertEqual(self.read.return_value.status, expected)
            self.assertFalse(self.resolve())
        reply = {"id": 9, "parent": {"id": 42}, "user": {"account_id": "human"}}
        self.read.return_value = review_threads([reply, opener()], "bot")[42]
        self.assertFalse(self.resolve())
        self.post.assert_not_called()

    def test_conflict_requires_readback(self):
        self.post.return_value.status_code = 409
        self.post.return_value.raise_for_status.side_effect = OSError
        self.read.side_effect = [self.read.return_value, self.closed]
        self.assertFalse(self.resolve())
        self.read.side_effect = None
        with self.assertRaises(OSError):
            self.resolve()

    def test_stale_head_or_base(self):
        for pair in (("new", "base"), ("head", "new")):
            self.fresh.return_value = pair
            with self.assertRaises(RuntimeError):
                self.resolve()
        self.post.assert_not_called()

    def test_concurrent_push_after_post(self):
        self.fresh.side_effect = [self.pair, ("new", "base")]
        with self.assertRaisesRegex(RuntimeError, "during"):
            self.resolve()
        self.post.assert_called_once()

    def test_failed_or_unconfirmed_write(self):
        for code in (400, 403, 404, 429, 500):
            self.post.return_value.status_code = code
            self.post.return_value.raise_for_status.side_effect = OSError
            with self.assertRaises(OSError):
                self.resolve()
        self.post.return_value.raise_for_status.side_effect = None
        self.post.return_value.status_code = 200
        with self.assertRaises(RuntimeError):
            self.resolve()
        self.post.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            self.resolve()

    def test_closed_pr(self):
        pr = {"source": {"commit": {"hash": "h"}}, "destination": {"commit": {"hash": "b"}}}
        with self.assertRaises(ValueError):
            revision(dict(pr, state="MERGED"))
        self.assertEqual(revision(dict(pr, state="OPEN")), ("h", "b"))
