# /// script
# dependencies = ["boto3", "botocore[crt]"]
# ///
"""The agent's memory of a review: Amazon OpenSearch Memory, local or on AWS.

One client seam. OSM_ENDPOINT points at the local service; without it boto3
reaches the real one. The space comes from OSM_SPACE_ID, which the stack
outputs.

Usage (from the chapter root):
  PYTHONPATH=src uv run src/memory.py --actor underwriter-ada --session CASE-20260000 --recall "what was excluded"
"""

import argparse
import os
import time

import boto3

REGION = os.environ.get("AWS_REGION", "us-east-1")
# A review is one underwriter working one case, so the case reference is the
# session: coming back to the case comes back to what was said about it.
SEMANTIC = "case-facts"
SUMMARY = "review-summary"


def client():
    """Return the OpenSearch Memory client, local when OSM_ENDPOINT is set."""
    endpoint = os.environ.get("OSM_ENDPOINT")
    if endpoint:
        return boto3.client(
            "opensearchmemory",
            region_name=REGION,
            endpoint_url=endpoint,
            aws_access_key_id="local",
            aws_secret_access_key="localsecret",
        )
    return boto3.client("opensearchmemory", region_name=REGION)


def space_id() -> str:
    """Return the space the chapter writes to."""
    found = os.environ.get("OSM_SPACE_ID")
    if not found:
        raise RuntimeError(
            "OSM_SPACE_ID is unset; the stack outputs it as MemorySpaceId"
        )
    return found


def remember(actor: str, session: str, turns: list[tuple[str, str]], case: str) -> str:
    """Write one exchange to the review's session and return the event id.

    The call returns once the event is stored. The facts and the summary are
    extracted afterwards, so a recall straight after a write can come back empty.
    """
    messages = [{"role": role, "content": {"text": text}} for role, text in turns]
    event = client().create_event(
        spaceId=space_id(),
        actorId=actor,
        sessionId=session,
        metadata={"case_id": case},
        payload={
            "conversational": {
                "unified": {"source": {"object": {"messages": messages}}}
            }
        },
    )
    return event["event"]["eventId"]


def recall(actor: str, question: str, k: int = 5) -> list[dict]:
    """Return what this underwriter has been told that bears on the question.

    The actor is the request's own parameter rather than part of the query,
    which is what keeps one underwriter's memories out of another's search.
    """
    found = client().search_memories(
        spaceId=space_id(),
        actorId=actor,
        query={
            "hybrid": {
                "queries": [
                    {"match": {"memory_text": question}},
                    {"neural": {"memory_vector": {"query_text": question, "k": k}}},
                ]
            }
        },
        maxResults=k,
    )
    return found["memories"]


def wait_for_memories(actor: str, seconds: int) -> bool:
    """Poll until this actor has a memory, and say whether one arrived.

    Extraction runs after CreateEvent returns, and the managed service takes
    about a minute where the local one takes seconds, so a run that reads back
    what it just wrote has to wait for it.
    """
    deadline = time.time() + seconds
    while time.time() < deadline:
        if client().list_memories(spaceId=space_id(), actorIds=[actor])["memories"]:
            return True
        time.sleep(5)
    return False


def main() -> None:
    """Write an exchange to a review, or read back what it remembers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", required=True, help="the underwriter")
    parser.add_argument("--session", help="the case reference under review")
    parser.add_argument("--said", help="what the underwriter said")
    parser.add_argument("--answered", help="what the agent answered")
    parser.add_argument("--recall", help="a question to put to the memory")
    parser.add_argument(
        "--wait", type=int, default=0, help="seconds to wait for extraction first"
    )
    args = parser.parse_args()

    if args.said:
        turns = [("USER", args.said)]
        if args.answered:
            turns.append(("ASSISTANT", args.answered))
        event = remember(args.actor, args.session, turns, args.session or "unfiled")
        print(f"remembered {event}")
    if args.recall:
        if args.wait and not wait_for_memories(args.actor, args.wait):
            raise SystemExit(f"no memory extracted within {args.wait}s")
        for memory in recall(args.actor, args.recall):
            print(
                f"{memory['score']:.3f}  [{memory['strategyName']}] {memory['content']}"
            )


if __name__ == "__main__":
    main()
