"""The local OpenSearch Memory serves the osm operations boto3 sends it."""

import importlib.util
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import boto3
import pytest
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parent.parent
OPENSEARCH_URL = "http://localhost:9200"
OLLAMA_URL = "http://localhost:11434"
ACTOR = "underwriter-ada"
TURNS = [
    ("USER", "I am reviewing CASE-20260000 for 12 months at 18 percent."),
    ("ASSISTANT", "The statement shows monthly income 940000, repayments 210000."),
    ("USER", "Exclude the two own-account transfers and recompute the ratio."),
    ("ASSISTANT", "Excluding those transfers the debt-to-income ratio is 0.31."),
]


def _reachable(url: str) -> bool:
    """Return whether something answers at url."""
    try:
        urllib.request.urlopen(url, timeout=3)
    except (urllib.error.HTTPError, urllib.error.URLError, OSError):
        return False
    return True


def _free_port() -> int:
    """Return a port nothing is listening on."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _conversation(turns: list[tuple[str, str]]) -> dict:
    """Return the turns as a conversational event payload."""
    messages = [{"role": role, "content": {"text": text}} for role, text in turns]
    return {
        "conversational": {"unified": {"source": {"object": {"messages": messages}}}}
    }


@pytest.fixture(scope="module")
def osm():
    """Start the shim on a free port and return a boto3 client pointed at it."""
    if not _reachable(f"{OPENSEARCH_URL}/_cluster/health"):
        pytest.skip("no local OpenSearch; `make up STORE=opensearch`")
    if not _reachable(f"{OLLAMA_URL}/api/tags"):
        pytest.skip("no local Ollama; extraction and embeddings need it")
    port = _free_port()
    mp = pytest.MonkeyPatch()
    mp.setenv("OPENSEARCH_URL", OPENSEARCH_URL)
    mp.setenv("OLLAMA_URL", OLLAMA_URL)
    spec = importlib.util.spec_from_file_location(
        "osm_server", ROOT / "local" / "memory" / "server.py"
    )
    assert spec and spec.loader
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    server.bootstrap()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    client = boto3.client(
        "opensearchmemory",
        region_name="us-east-1",
        endpoint_url=f"http://127.0.0.1:{port}",
        aws_access_key_id="local",
        aws_secret_access_key="localsecret",
    )
    yield client
    httpd.shutdown()
    mp.undo()


@pytest.fixture
def space(osm):
    """Create a space with both strategies and delete it afterwards."""
    made = osm.create_space(
        name=f"ch09-test-{_free_port()}",
        memoryStrategies=[
            {"type": "SEMANTIC", "name": "case-facts"},
            {"type": "SUMMARY", "name": "review-summary"},
        ],
        eventExpiryDays=30,
        memoryExpiryDays=90,
    )
    yield made
    osm.delete_space(spaceId=made["spaceId"])


def _wait_for_memories(osm, space_id: str, kinds: set[str], seconds: int = 180) -> list:
    """Return the space's memories once every wanted strategy type has written one."""
    deadline = time.time() + seconds
    found: list = []
    while time.time() < deadline:
        found = osm.list_memories(spaceId=space_id, actorIds=[ACTOR])["memories"]
        if {m["memoryType"] for m in found} >= kinds:
            return found
        time.sleep(2)
    return found


def test_a_new_space_is_creating_then_active(osm, space):
    """CreateSpace answers before provisioning, so the caller polls GetSpace."""
    assert space["spaceId"].startswith("sp-")
    assert space["status"] == "CREATING"
    assert space["arn"].endswith(f":space/{space['spaceId']}")
    got = osm.get_space(spaceId=space["spaceId"])
    assert got["status"] == "ACTIVE"
    assert got["eventExpiryDays"] == 30
    assert got["memoryExpiryDays"] == 90
    assert [s["name"] for s in got["memoryStrategies"]] == [
        "case-facts",
        "review-summary",
    ]


def test_a_repeated_space_name_conflicts(osm, space):
    """A space name is unique in the account, and the second attempt says so."""
    with pytest.raises(ClientError) as err:
        osm.create_space(name=osm.get_space(spaceId=space["spaceId"])["name"])
    assert err.value.response["Error"]["Code"] == "ConflictException"


def test_the_event_lands_before_its_memories_do(osm, space):
    """Extraction is asynchronous: the event returns, the memories follow."""
    event = osm.create_event(
        spaceId=space["spaceId"],
        actorId=ACTOR,
        sessionId="review-CASE-20260000",
        payload=_conversation(TURNS),
    )["event"]
    assert event["sessionId"] == "review-CASE-20260000"
    found = _wait_for_memories(osm, space["spaceId"], {"SEMANTIC", "SUMMARY"})
    assert {m["memoryType"] for m in found} == {"SEMANTIC", "SUMMARY"}
    # A session gets one summary; the facts are however many the turns carry.
    assert len([m for m in found if m["memoryType"] == "SUMMARY"]) == 1


def test_a_search_reads_one_underwriter_only(osm, space):
    """Memories belong to an actor, and another actor's search cannot see them."""
    osm.create_event(
        spaceId=space["spaceId"], actorId=ACTOR, payload=_conversation(TURNS)
    )
    _wait_for_memories(osm, space["spaceId"], {"SEMANTIC"})
    query = {"match": {"memory_text": "income"}}
    mine = osm.search_memories(spaceId=space["spaceId"], actorId=ACTOR, query=query)
    theirs = osm.search_memories(
        spaceId=space["spaceId"], actorId="underwriter-bob", query=query
    )
    assert mine["memories"]
    assert theirs["memories"] == []


def test_the_actor_is_not_a_query_field(osm, space):
    """The actor is the top-level parameter, so a query that filters on it fails."""
    with pytest.raises(ClientError) as err:
        osm.search_memories(
            spaceId=space["spaceId"],
            actorId=ACTOR,
            query={"term": {"system_metadata.actor_id": "underwriter-bob"}},
        )
    assert err.value.response["Error"]["Code"] == "ValidationException"


def test_reserved_metadata_keys_are_refused(osm, space):
    """The service keeps some metadata keys, and an event cannot set them."""
    with pytest.raises(ClientError) as err:
        osm.create_event(
            spaceId=space["spaceId"],
            actorId=ACTOR,
            metadata={"documentS3Url": "s3://somewhere/file.pdf"},
            payload=_conversation(TURNS[:1]),
        )
    assert err.value.response["Error"]["Code"] == "ValidationException"


def test_an_unknown_space_is_not_found(osm):
    """A space id that was never created reads as missing, not as empty."""
    with pytest.raises(ClientError) as err:
        osm.get_space(spaceId="sp-000000000000")
    assert err.value.response["Error"]["Code"] == "ResourceNotFoundException"


def test_the_ids_look_like_the_service_mints_them(osm, space):
    """Local ids carry the service's own prefixes, read off a deployed space."""
    event = osm.create_event(
        spaceId=space["spaceId"], actorId=ACTOR, payload=_conversation(TURNS[:2])
    )["event"]
    assert re.fullmatch(r"ev-[0-9a-z]{12}", event["eventId"])
    found = _wait_for_memories(osm, space["spaceId"], {"SEMANTIC"})
    assert all(re.fullmatch(r"mem-[0-9a-f-]{36}", m["memoryId"]) for m in found)


def test_a_found_event_carries_what_matched(osm, space):
    """SearchEvents answers with the match and its score, not the write's ids."""
    osm.create_event(
        spaceId=space["spaceId"],
        actorId=ACTOR,
        sessionId="review-CASE-20260000",
        payload=_conversation(TURNS),
    )
    found = osm.search_events(
        spaceId=space["spaceId"],
        actorId=ACTOR,
        query={"match": {"event_text": "transfers"}},
    )["events"]
    assert found
    first = found[0]
    assert set(first) == {
        "eventId",
        "score",
        "systemMetadata",
        "metadata",
        "matchedContent",
    }
    assert first["systemMetadata"]["sessionId"] == "review-CASE-20260000"
