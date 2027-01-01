import pytest

from app import text

GOOD = '<path d="M10 10 L90 10 L90 80 L50 95 L10 80 Z"/>'


def test_good_reply_accepted_inside_code_fence():
    assert "<svg" in text.generate("house", ask=lambda _: f"```svg\n{GOOD}\n```")


@pytest.mark.parametrize("reply", [
    "I cannot draw that",
    '<path d="M0 0 L10 10 Z M20 20 L30 30 Z"/>',
    '<path d="M10 50 L90 50 Z"/>',
    '<path d="M0 0 <script>"/>',
])
def test_bad_replies_rejected(reply):
    with pytest.raises(RuntimeError):
        text.generate("x", ask=lambda _: reply, attempts=1)


def test_retry_reports_the_problem():
    prompts, replies = [], iter(["nonsense", GOOD])

    def ask(prompt):
        prompts.append(prompt)
        return next(replies)

    text.generate("house", ask=ask)
    assert "rejected" in prompts[1]


def test_slug_is_a_safe_file_name():
    assert text.slug("A Running Horse!/..") == "a_running_horse"
