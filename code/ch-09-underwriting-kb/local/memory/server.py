"""A from-source Amazon OpenSearch Memory for the local stack: the operations ch-09 uses.

Spaces, events and memories over the local OpenSearch container, with Ollama
extracting the memories and embedding them. The protocol is the service's own:
AWS JSON 1.0 on POST /, dispatched by X-Amz-Target, so boto3 reaches it with
nothing but endpoint_url changed.

Usage:
  OPENSEARCH_URL=http://search:9200 OLLAMA_URL=http://host.docker.internal:11434 python server.py
"""

import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("PORT", "9230"))
OPENSEARCH_URL = os.environ.get("OPENSEARCH_URL", "http://localhost:9200").rstrip("/")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "mxbai-embed-large")
TEXT_MODEL = os.environ.get("OLLAMA_TEXT_MODEL", "qwen3:4b")
EMBED_DIM = int(os.environ.get("EMBED_DIM", "1024"))
REGION = os.environ.get("AWS_REGION", "us-east-1")
ACCOUNT = os.environ.get("ACCOUNT_ID", "000000000000")

# The ids the service mints: a space is sp- and 12 hex, an event ev- and 12
# of base36, a memory mem- and a uuid. Read off a real space, so a local id
# cannot pass a check that a deployed one would fail.
SPACES = "osm_spaces"
EVENTS = "osm_events"
MEMORIES = "osm_memories"
PIPELINE = "osm-hybrid"

# The service's own defaults, from the API reference.
DEFAULT_EVENT_EXPIRY_DAYS = 90
DEFAULT_MAX_RESULTS = 20
STRATEGY_TYPES = ("SEMANTIC", "SUMMARY", "CUSTOM")
# Metadata keys the service keeps for itself.
RESERVED_METADATA = ("documentS3Source", "documentS3Url")
# actorId and sessionId are filtered by the top-level field, never by the query.
NON_FILTERABLE = ("system_metadata.actor_id", "system_metadata.session_id")


class OsmError(Exception):
    """An error in the shape OpenSearch Memory clients expect."""

    def __init__(self, kind: str, message: str, status: int = 400):
        super().__init__(message)
        self.kind = kind
        self.status = status


def _validation(message: str) -> OsmError:
    """Return a ValidationException carrying message."""
    return OsmError("ValidationException", message)


# -------------------------------------------------------------------------------
# OpenSearch and Ollama
# -------------------------------------------------------------------------------
def _call(url: str, body: dict | None = None, method: str = "GET") -> dict:
    """Send one JSON request and return the parsed reply."""
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as reply:
            return json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", "replace")[:400]
        raise OsmError("InternalServerException", f"{url}: {detail}", 500) from err
    except urllib.error.URLError as err:
        raise OsmError("InternalServerException", f"{url}: {err}", 500) from err


def search(index: str, body: dict, pipeline: str | None = None) -> list[dict]:
    """Run one search and return its hits."""
    url = f"{OPENSEARCH_URL}/{index}/_search"
    if pipeline:
        url = f"{url}?search_pipeline={pipeline}"
    return _call(url, body, "POST")["hits"]["hits"]


def embed(text: str) -> list[float]:
    """Return the Ollama embedding of text."""
    reply = _call(
        f"{OLLAMA_URL}/api/embeddings", {"model": EMBED_MODEL, "prompt": text}, "POST"
    )
    return reply["embedding"]


def extract(turns: list[dict], kind: str, prompt: str | None) -> list[str]:
    """Return the memories a strategy takes from one event's turns."""
    conversation = "\n".join(f"{t['role']}: {t['text']}" for t in turns)
    instruction = prompt or (
        "Summarize this conversation as a single entry."
        if kind == "SUMMARY"
        else "List the durable facts worth remembering about this user."
    )
    reply = _call(
        f"{OLLAMA_URL}/api/chat",
        {
            "model": TEXT_MODEL,
            "stream": False,
            # A reasoning model spends minutes on a summary it answers in seconds
            # without one, and extraction is the slow half of writing an event.
            "think": False,
            "format": {
                "type": "object",
                "properties": {
                    "memories": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["memories"],
            },
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"{instruction}\nReturn JSON: a 'memories' array of short"
                        f" self-contained statements.\n\n{conversation}"
                    ),
                }
            ],
        },
        "POST",
    )
    try:
        found = json.loads(reply["message"]["content"])["memories"]
    except (KeyError, ValueError):
        return []
    kept = [str(m).strip() for m in found if str(m).strip()]
    # A SUMMARY strategy summarizes the session, so it writes one memory.
    return kept[:1] if kind == "SUMMARY" else kept


# -------------------------------------------------------------------------------
# Indices
# -------------------------------------------------------------------------------
def bootstrap() -> None:
    """Create the three indices and the hybrid search pipeline if they are absent."""
    _call(
        f"{OPENSEARCH_URL}/_search/pipeline/{PIPELINE}",
        {
            "phase_results_processors": [
                {
                    "normalization-processor": {
                        "normalization": {"technique": "min_max"},
                        "combination": {
                            "technique": "arithmetic_mean",
                            "parameters": {"weights": [0.5, 0.5]},
                        },
                    }
                }
            ]
        },
        "PUT",
    )
    metadata = {
        "system_metadata": {
            "properties": {
                "actor_id": {"type": "keyword"},
                "session_id": {"type": "keyword"},
                "created_at": {"type": "date"},
                "updated_at": {"type": "date"},
            }
        },
        "metadata": {"type": "object", "enabled": True},
        "space_id": {"type": "keyword"},
    }
    wanted = {
        SPACES: {"mappings": {"properties": {"name": {"type": "keyword"}}}},
        EVENTS: {
            "mappings": {
                "properties": {
                    **metadata,
                    "event_text": {"type": "text"},
                    "turns": {"type": "object", "enabled": False},
                }
            }
        },
        MEMORIES: {
            "settings": {"index.knn": True, "number_of_shards": 1},
            "mappings": {
                "properties": {
                    **metadata,
                    "memory_text": {"type": "text"},
                    "memory_vector": {
                        "type": "knn_vector",
                        "dimension": EMBED_DIM,
                        "method": {
                            "name": "hnsw",
                            "engine": "lucene",
                            "space_type": "cosinesimil",
                        },
                    },
                    "memory_type": {"type": "keyword"},
                    "strategy_name": {"type": "keyword"},
                    "expires_at": {"type": "date"},
                    "source_event_ids": {"type": "keyword"},
                }
            },
        },
    }
    for index, body in wanted.items():
        try:
            _call(f"{OPENSEARCH_URL}/{index}", method="HEAD")
        except OsmError:
            _call(f"{OPENSEARCH_URL}/{index}", body, "PUT")


def get_space(space_id: str) -> dict:
    """Return the stored space, or raise ResourceNotFoundException."""
    try:
        found = _call(f"{OPENSEARCH_URL}/{SPACES}/_doc/{space_id}")
    except OsmError as err:
        raise OsmError(
            "ResourceNotFoundException", f"space {space_id} does not exist", 404
        ) from err
    if not found.get("found"):
        raise OsmError(
            "ResourceNotFoundException", f"space {space_id} does not exist", 404
        )
    return found["_source"]


# -------------------------------------------------------------------------------
# Spaces
# -------------------------------------------------------------------------------
def create_space(body: dict) -> dict:
    """Create a space and the strategies that extract its memories."""
    name = body.get("name")
    if not name:
        raise _validation("name is required")
    taken = search(SPACES, {"size": 1, "query": {"term": {"name": name}}})
    if taken:
        raise OsmError("ConflictException", f"a space named {name} already exists", 409)
    strategies = body.get("memoryStrategies") or []
    if len(strategies) > 10:
        raise _validation("a space holds at most 10 memory strategies")
    for strategy in strategies:
        if strategy.get("type") not in STRATEGY_TYPES:
            raise _validation(f"memory strategy type must be one of {STRATEGY_TYPES}")
    space_id = "sp-" + secrets.token_hex(6)
    space = {
        "spaceId": space_id,
        "arn": f"arn:aws:osm:{REGION}:{ACCOUNT}:space/{space_id}",
        "name": name,
        "status": "ACTIVE",
        "createdAt": time.time(),
        "memoryStrategies": strategies,
        "eventExpiryDays": body.get("eventExpiryDays", DEFAULT_EVENT_EXPIRY_DAYS),
        # Omitted means memories never expire, and so does 0.
        "memoryExpiryDays": body.get("memoryExpiryDays", 0),
        "extractionModelId": body.get("extractionModelId", TEXT_MODEL),
    }
    _call(f"{OPENSEARCH_URL}/{SPACES}/_doc/{space_id}?refresh=true", space, "PUT")
    # CreateSpace answers before provisioning finishes, so the caller polls GetSpace.
    return {
        "spaceId": space_id,
        "arn": space["arn"],
        "name": name,
        "status": "CREATING",
        "createdAt": space["createdAt"],
    }


def get_space_op(body: dict) -> dict:
    """Return a space and its configuration."""
    space = get_space(body.get("spaceId", ""))
    return {k: v for k, v in space.items() if v is not None}


def list_spaces(body: dict) -> dict:
    """Return the account's spaces."""
    hits = search(
        SPACES,
        {
            "size": min(int(body.get("maxResults", 100)), 100),
            "query": {"match_all": {}},
        },
    )
    keep = ("spaceId", "arn", "name", "status", "createdAt")
    return {"spaces": [{k: h["_source"][k] for k in keep} for h in hits]}


def delete_space(body: dict) -> dict:
    """Delete a space with its events and memories."""
    space_id = body.get("spaceId", "")
    get_space(space_id)
    for index in (EVENTS, MEMORIES):
        _call(
            f"{OPENSEARCH_URL}/{index}/_delete_by_query?refresh=true",
            {"query": {"term": {"space_id": space_id}}},
            "POST",
        )
    _call(f"{OPENSEARCH_URL}/{SPACES}/_doc/{space_id}?refresh=true", method="DELETE")
    return {"spaceId": space_id, "status": "DELETING"}


# -------------------------------------------------------------------------------
# Events
# -------------------------------------------------------------------------------
def _event_id() -> str:
    """Return an event id in the service's shape: ev- and 12 of base36."""
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    return "ev-" + "".join(secrets.choice(alphabet) for _ in range(12))


def _turns(payload: dict) -> list[dict]:
    """Return the conversation turns of an event payload."""
    if "conversational" not in payload:
        raise _validation("this local stack serves conversational payloads only")
    messages = payload["conversational"]["unified"]["source"]["object"]["messages"]
    return [
        {"role": m["role"], "text": m["content"]["text"]}
        for m in messages
        if m.get("content", {}).get("text")
    ]


def _check_metadata(metadata: dict) -> None:
    """Reject the metadata keys the service reserves."""
    for key in metadata:
        if key.startswith("x-amz-") or key in RESERVED_METADATA:
            raise _validation(f"metadata key {key} is reserved")


def _write_memories(space: dict, event: dict, turns: list[dict]) -> None:
    """Run the space's strategies over one event and index what they return.

    Runs on its own thread, so a strategy that fails says so here rather than
    leaving the caller with an event and no memories and no reason.
    """
    try:
        _run_strategies(space, event, turns)
    except OsmError as err:
        print(f"extraction failed for event {event['eventId']}: {err}", flush=True)


def _run_strategies(space: dict, event: dict, turns: list[dict]) -> None:
    """Index the memories each of the space's strategies takes from one event."""
    expiry_days = space.get("memoryExpiryDays") or 0
    for strategy in space.get("memoryStrategies") or []:
        configuration = strategy.get("configuration") or {}
        for content in extract(
            turns, strategy["type"], configuration.get("extractionPrompt")
        ):
            memory = {
                "space_id": space["spaceId"],
                "memory_text": content,
                "memory_vector": embed(content),
                "memory_type": strategy["type"],
                "strategy_name": strategy.get("name", strategy["type"]),
                "system_metadata": {
                    "actor_id": event["actorId"],
                    "session_id": event["sessionId"],
                    "created_at": event["eventTimestamp"] * 1000,
                    "updated_at": event["eventTimestamp"] * 1000,
                },
                "metadata": event.get("metadata") or {},
                "source_event_ids": [event["eventId"]],
            }
            if expiry_days:
                memory["expires_at"] = (
                    event["eventTimestamp"] + expiry_days * 86400
                ) * 1000
            _call(
                f"{OPENSEARCH_URL}/{MEMORIES}/_doc/mem-{uuid.uuid4()}?refresh=true",
                memory,
                "PUT",
            )


def create_event(body: dict) -> dict:
    """Store one event and, unless infer is false, extract its memories."""
    space = get_space(body.get("spaceId", ""))
    actor_id = body.get("actorId")
    if not actor_id:
        raise _validation("actorId is required")
    if "payload" not in body:
        raise _validation("payload is required")
    metadata = body.get("metadata") or {}
    _check_metadata(metadata)
    turns = _turns(body["payload"])
    event = {
        "eventId": _event_id(),
        "spaceId": space["spaceId"],
        "actorId": actor_id,
        # A session is generated when the caller omits one, and comes back in the reply.
        "sessionId": body.get("sessionId") or uuid.uuid4().hex,
        "eventTimestamp": body.get("eventTimestamp") or time.time(),
    }
    _call(
        f"{OPENSEARCH_URL}/{EVENTS}/_doc/{event['eventId']}?refresh=true",
        {
            "space_id": space["spaceId"],
            "event_text": "\n".join(t["text"] for t in turns),
            "turns": turns,
            "metadata": metadata,
            "system_metadata": {
                "actor_id": actor_id,
                "session_id": event["sessionId"],
                "created_at": event["eventTimestamp"] * 1000,
            },
        },
        "PUT",
    )
    if body.get("infer", True):
        # Extraction is asynchronous on AWS: the call returns once the event is
        # stored, and SearchMemories finds the memories only once a strategy has
        # run. Doing it on a thread here keeps that timing visible locally.
        threading.Thread(
            target=_write_memories,
            args=(space, {**event, "metadata": metadata}, turns),
            daemon=True,
        ).start()
    return {"event": event}


def search_events(body: dict) -> dict:
    """Search a space's stored events."""
    space = get_space(body.get("spaceId", ""))
    if not body.get("actorId"):
        raise _validation("actorId is required")
    where = [
        {"term": {"space_id": space["spaceId"]}},
        {"term": {"system_metadata.actor_id": body["actorId"]}},
    ]
    if body.get("sessionIds"):
        where.append({"terms": {"system_metadata.session_id": body["sessionIds"]}})
    hits = search(
        EVENTS,
        {
            "size": _max_results(body),
            "query": {
                "bool": {
                    "must": body.get("query") or {"match_all": {}},
                    "filter": where,
                }
            },
        },
    )
    # A found event carries what matched and how well, not the ids the write
    # returned: the caller already has those.
    return {
        "events": [
            {
                "eventId": hit["_id"],
                "score": hit["_score"],
                "systemMetadata": {
                    "actorId": hit["_source"]["system_metadata"]["actor_id"],
                    "sessionId": hit["_source"]["system_metadata"]["session_id"],
                    "createdAt": hit["_source"]["system_metadata"]["created_at"] / 1000,
                },
                "metadata": hit["_source"].get("metadata") or {},
                "matchedContent": hit["_source"]["event_text"],
            }
            for hit in hits
        ]
    }


# -------------------------------------------------------------------------------
# Memories
# -------------------------------------------------------------------------------
def _max_results(body: dict) -> int:
    """Return the requested page size, inside the service's 1 to 100 range."""
    size = int(body.get("maxResults", DEFAULT_MAX_RESULTS))
    if not 1 <= size <= 100:
        raise _validation("maxResults must be between 1 and 100")
    return size


def _translate(query: dict) -> dict:
    """Return the query with its neural clauses resolved to k-NN."""
    if list(query) == ["neural"]:
        field, spec = next(iter(query["neural"].items()))
        text = spec.get("query_text", "")
        if len(text) > 2048:
            raise _validation("a neural query text is at most 2,048 characters")
        return {"knn": {field: {"vector": embed(text), "k": int(spec.get("k", 10))}}}
    if list(query) == ["hybrid"]:
        return {
            "hybrid": {"queries": [_translate(q) for q in query["hybrid"]["queries"]]}
        }
    return query


def _reject_non_filterable(query: dict) -> None:
    """Raise when a query filters on the actor or session fields."""
    rendered = json.dumps(query)
    for field in NON_FILTERABLE:
        if field in rendered:
            raise _validation(
                f"{field} is not filterable; use the top-level actorId (nonFilterableField)"
            )


def _scoped(query: dict, where: list[dict]) -> dict:
    """Return the query narrowed to a space and an actor.

    A hybrid query stays at the top level, so each of its halves carries the
    filter instead.
    """
    if list(query) == ["hybrid"]:
        halves = [
            {"bool": {"must": q, "filter": where}} for q in query["hybrid"]["queries"]
        ]
        return {"hybrid": {"queries": halves}}
    return {"bool": {"must": query, "filter": where}}


def search_memories(body: dict) -> dict:
    """Search one actor's memories in a space, by relevance."""
    space = get_space(body.get("spaceId", ""))
    actor_id = body.get("actorId")
    if not actor_id:
        raise _validation("actorId is required")
    if "query" not in body:
        raise _validation("query is required")
    _reject_non_filterable(body["query"])
    where: list[dict] = [
        {"term": {"space_id": space["spaceId"]}},
        {"term": {"system_metadata.actor_id": actor_id}},
    ]
    wanted = {s["memoryType"] for s in body.get("memoryStrategies") or []}
    if wanted:
        where.append({"terms": {"memory_type": sorted(wanted)}})
    query = _translate(body["query"])
    hits = search(
        MEMORIES,
        {"size": _max_results(body), "query": _scoped(query, where)},
        PIPELINE if "hybrid" in query else None,
    )
    return {"memories": [_memory(hit, hit["_score"]) for hit in hits if _current(hit)]}


def list_memories(body: dict) -> dict:
    """List a space's memories, newest first."""
    space = get_space(body.get("spaceId", ""))
    where = [{"term": {"space_id": space["spaceId"]}}]
    if body.get("actorIds"):
        where.append({"terms": {"system_metadata.actor_id": body["actorIds"]}})
    if body.get("sessionIds"):
        where.append({"terms": {"system_metadata.session_id": body["sessionIds"]}})
    wanted = {s["memoryType"] for s in body.get("memoryStrategies") or []}
    if wanted:
        where.append({"terms": {"memory_type": sorted(wanted)}})
    order = {"CREATED_AT": "created_at", "UPDATED_AT": "updated_at"}
    field = order[body.get("sortBy", "CREATED_AT")]
    hits = search(
        MEMORIES,
        {
            "size": _max_results(body),
            "query": {"bool": {"filter": where}},
            "sort": [
                {f"system_metadata.{field}": body.get("sortOrder", "DESC").lower()}
            ],
        },
    )
    # A list gives what a memory is and when, never its text: that is a search.
    listed = [_memory(hit, None) for hit in hits if _current(hit)]
    return {
        "memories": [{k: v for k, v in m.items() if k != "content"} for m in listed]
    }


def _current(hit: dict) -> bool:
    """Return whether the memory is still inside the space's retention."""
    expires = hit["_source"].get("expires_at")
    return expires is None or expires / 1000 > time.time()


def _memory(hit: dict, score: float | None) -> dict:
    """Return one stored memory in the shape the API returns."""
    source = hit["_source"]
    system = source["system_metadata"]
    found = {
        "memoryId": hit["_id"],
        "memoryType": source["memory_type"],
        "strategyName": source["strategy_name"],
        "content": source["memory_text"],
        "systemMetadata": {
            "actorId": system["actor_id"],
            "sessionId": system["session_id"],
            "createdAt": system["created_at"] / 1000,
            "updatedAt": system["updated_at"] / 1000,
        },
        "metadata": source.get("metadata") or {},
        "sourceEventIds": source.get("source_event_ids") or [],
    }
    if score is not None:
        found["score"] = score
    return found


OPERATIONS = {
    "CreateSpace": create_space,
    "GetSpace": get_space_op,
    "ListSpaces": list_spaces,
    "DeleteSpace": delete_space,
    "CreateEvent": create_event,
    "SearchEvents": search_events,
    "SearchMemories": search_memories,
    "ListMemories": list_memories,
}


class Handler(BaseHTTPRequestHandler):
    """Serve the osm operations the chapter calls."""

    def do_GET(self):
        """Answer the health check."""
        self._send(200, {"ok": True})

    def do_POST(self):
        """Dispatch one osm operation by its X-Amz-Target."""
        target = self.headers.get("X-Amz-Target", "").split(".")[-1]
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        operation = OPERATIONS.get(target)
        try:
            if operation is None:
                raise OsmError("InvalidAction", f"{target} is not supported locally")
            self._send(200, operation(body))
        except OsmError as err:
            self._send(err.status, {"__type": err.kind, "message": str(err)}, err.kind)

    def _send(self, code: int, payload: dict, error: str | None = None) -> None:
        """Write one AWS JSON 1.0 reply."""
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/x-amz-json-1.0")
        self.send_header("Content-Length", str(len(data)))
        if error:
            self.send_header("x-amzn-ErrorType", error)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args) -> None:
        """Keep the server quiet."""


if __name__ == "__main__":
    for attempt in range(60):
        try:
            bootstrap()
            break
        except OsmError:
            time.sleep(2)
    else:
        raise SystemExit(f"{OPENSEARCH_URL} never answered")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
