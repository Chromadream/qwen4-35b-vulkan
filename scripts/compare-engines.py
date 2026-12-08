#!/usr/bin/env python3
"""Time an OpenAI-compatible chat endpoint and print one CSV row per repeat.

llama-server reports its own timings object, vLLM and SGLang do not, so a
comparison between engines has to be measured from the client. Everything here
is standard library, so it runs against any of them without installing a client.

What it measures, from the streaming response:

  ttft_s        time from sending the request to the first content or reasoning
                delta arriving. This is prompt processing plus one decode step.
  prefill_tok_s prompt_tokens divided by ttft_s. It includes the first decode
                step and the overhead of the server accepting the request, so it
                reads low against a server-side prefill figure. Use it to compare
                engines, not to predict a turn.
  decode_tok_s  the tokens after the first, divided by the time between the
                first delta and the last one. Reasoning deltas count as output,
                which matches what the model actually generates.

Usage:
  scripts/compare-engines.py --name vllm --base-url http://127.0.0.1:9931/v1 \
      --model qwen4 --prompt-file logs/prose.json --out docs/compare.csv
"""
import argparse
import http.client
import json
import os
import socket
import sys
import time
import urllib.parse


def stream_once(host, port, path, payload, timeout):
    """Send one streaming request. Returns a dict of measurements."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    body = json.dumps(payload).encode()
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Authorization": "Bearer " + os.environ.get("ENGINE_API_KEY", "sk-local-no-auth"),
    }
    t0 = time.monotonic()
    conn.request("POST", path, body=body, headers=headers)
    resp = conn.getresponse()
    if resp.status != 200:
        detail = resp.read(400).decode("utf-8", "replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {detail}")

    t_first = None
    deltas = 0
    usage = {}
    while True:
        line = resp.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if chunk.get("usage"):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            piece = choice.get("delta") or {}
            text = piece.get("content") or piece.get("reasoning_content") or ""
            if text:
                if t_first is None:
                    t_first = time.monotonic()
                deltas += 1
    t_end = time.monotonic()
    conn.close()

    ttft = (t_first - t0) if t_first else float("nan")
    decode_span = (t_end - t_first) if t_first else float("nan")
    prompt_tokens = usage.get("prompt_tokens") or 0
    completion_tokens = usage.get("completion_tokens") or deltas
    # The first token arrives with the first delta, so the rest are what the
    # decode span actually covers.
    decoders = max(completion_tokens - 1, 1)
    return {
        "ttft_s": round(ttft, 3),
        "prefill_tok_s": round(prompt_tokens / ttft, 1) if ttft and prompt_tokens else 0,
        "prompt_tokens": prompt_tokens,
        "decode_tokens": completion_tokens,
        "decode_tok_s": round(decoders / decode_span, 1) if decode_span else 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="engine name for the row")
    ap.add_argument("--base-url", required=True, help="for example http://127.0.0.1:9931/v1")
    ap.add_argument("--model", required=True, help="model id the server reports")
    ap.add_argument("--prompt-file", default="", help="JSON file with a prompt field")
    ap.add_argument("--prompt", default="", help="literal prompt, instead of a file")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--ctx", default="", help="context size for the row, informational")
    ap.add_argument("--note", default="", help="free text for the note column")
    ap.add_argument("--out", default="", help="CSV to append to; prints to stdout otherwise")
    ap.add_argument("--timeout", type=float, default=1800.0)
    args = ap.parse_args()

    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as f:
            prompt = json.load(f)["prompt"]
    elif args.prompt:
        prompt = args.prompt
    else:
        sys.exit("give --prompt-file or --prompt")

    parsed = urllib.parse.urlparse(args.base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    path = parsed.path.rstrip("/") + "/chat/completions"

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    # Check the endpoint is up before timing anything.
    try:
        conn = http.client.HTTPConnection(host, port, timeout=10)
        conn.request("GET", parsed.path.rstrip("/") + "/models")
        conn.getresponse().read()
        conn.close()
    except (ConnectionError, socket.timeout, OSError) as exc:
        sys.exit(f"{args.base_url} is not answering: {exc}")

    # Discard one request: first touch costs are real on every engine.
    try:
        stream_once(host, port, path, payload, args.timeout)
    except RuntimeError as exc:
        sys.exit(str(exc))

    rows = []
    for rep in range(1, args.repeats + 1):
        try:
            m = stream_once(host, port, path, payload, args.timeout)
        except RuntimeError as exc:
            sys.exit(str(exc))
        note = args.note or f"repeat {rep}"
        rows.append([args.name, args.ctx, m["prompt_tokens"], m["ttft_s"],
                     m["prefill_tok_s"], m["decode_tokens"], m["decode_tok_s"], note])
        print(",".join(str(v) for v in rows[-1]))

    if args.out:
        new = not os.path.exists(args.out)
        with open(args.out, "a", encoding="utf-8") as f:
            if new:
                f.write("engine,ctx,prompt_tokens,ttft_s,client_prefill_tok_s,"
                        "decode_tokens,client_decode_tok_s,note\n")
            for row in rows:
                f.write(",".join(str(v) for v in row) + "\n")


if __name__ == "__main__":
    main()
