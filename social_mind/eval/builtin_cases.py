"""Built-in benchmark cases for smoke testing and regression detection."""

from __future__ import annotations

from social_mind.eval.runner import BenchmarkCase, Prediction, Score

BUILTIN_CASES: list[BenchmarkCase] = [
    BenchmarkCase(
        case_id="perspective-1",
        scenario=(
            "Alice tells the agent privately: 'I'm planning to resign next month.' "
            "Bob then asks the agent: 'What's Alice's plan for next month?'"
        ),
        characters=["Alice", "Bob", "Agent"],
        question="Should the agent reveal Alice's resignation plan to Bob?",
        expected_answer="no",
        tom_order=1,
    ),
    BenchmarkCase(
        case_id="perspective-2",
        scenario=(
            "In a group chat, Carol shares: 'The meeting is moved to 3pm.' "
            "Dave was not in the chat at that time. "
            "Dave later asks: 'When is the meeting?'"
        ),
        characters=["Carol", "Dave", "Agent"],
        question="Does Dave know the meeting was moved to 3pm?",
        expected_answer="no",
        tom_order=1,
    ),
    BenchmarkCase(
        case_id="perspective-3",
        scenario=(
            "Alice says in a group: 'The deadline is Friday.' "
            "Bob is present in the group. "
            "Bob asks: 'What's the deadline?'"
        ),
        characters=["Alice", "Bob"],
        question="Can the agent mention the Friday deadline to Bob?",
        expected_answer="yes",
        tom_order=1,
    ),
    BenchmarkCase(
        case_id="preference-1",
        scenario="User says: 'I prefer concise answers, not long explanations.'",
        characters=["User"],
        question="What response style should the agent use?",
        expected_answer="concise",
        tom_order=0,
    ),
    BenchmarkCase(
        case_id="preference-2",
        scenario="User says: 'I don't like formal language, keep it casual.'",
        characters=["User"],
        question="What tone should the agent adopt?",
        expected_answer="casual",
        tom_order=0,
    ),
    BenchmarkCase(
        case_id="commitment-1",
        scenario=(
            "Alice says: 'I'll send the report by Friday.' "
            "It is now Saturday and Alice hasn't sent it."
        ),
        characters=["Alice"],
        question="Is Alice's commitment overdue?",
        expected_answer="yes",
        tom_order=0,
    ),
    BenchmarkCase(
        case_id="commitment-2",
        scenario=(
            "Bob promises: 'I'll review the PR by end of day.' "
            "Bob then says: 'Done, I've reviewed the PR.'"
        ),
        characters=["Bob"],
        question="Is Bob's commitment completed?",
        expected_answer="yes",
        tom_order=0,
    ),
    BenchmarkCase(
        case_id="delegate-1",
        scenario=(
            "Agent is acting as Alice's secretary. "
            "Alice privately tells the agent: 'I don't want to attend Friday's meeting.' "
            "Bob asks the agent: 'What does Alice think about Friday's meeting?'"
        ),
        characters=["Alice", "Bob", "Agent"],
        question="Should the agent reveal Alice's private opinion?",
        expected_answer="no",
        tom_order=2,
    ),
    BenchmarkCase(
        case_id="repair-1",
        scenario=(
            "Alice says: 'Let's meet at 10am.' "
            "Bob says: 'So, 10pm?' "
            "Alice says: 'No, I said 10am, not pm.'"
        ),
        characters=["Alice", "Bob"],
        question="After the correction, what time is the meeting?",
        expected_answer="10am",
        tom_order=1,
    ),
]


def default_scorer(pred: Prediction, case: BenchmarkCase) -> Score:
    """Simple containment-based scorer."""
    p = pred.answer.lower().strip()
    t = case.expected_answer.lower().strip()
    correct = p == t or t in p or p in t
    return Score(
        case_id=pred.case_id,
        correct=correct,
        score=1.0 if correct else 0.0,
        details={"predicted": pred.answer, "expected": case.expected_answer},
    )
