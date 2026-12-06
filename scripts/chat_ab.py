"""Blind A/B: current Resonant Chat (live site) vs a simple chat (same model + 1 system prompt + RG memory + web search).

A: POST /api/resonant-chat/message/stream on the live API, one fresh chat per question (memory shared via RG memory).
B: OpenAI Responses API, gpt-5.4-mini, short system prompt, RG memory recall for the same user, built-in web_search.
Judge: gpt-5.5, sees the question + the user's true profile, answers in random order as X/Y, never which system.
Writes chat_ab_results.jsonl and prints a summary. Uses the throwaway smoke-test account only.
"""
import concurrent.futures as cf, json, os, random, time
import requests

HERE = "/tmp"
# Runs inside chat_service on the server: calls chat/memory directly with the identity headers the gateway adds.
API = "http://localhost:8000"
MEM = "http://memory_service:8000"
ST = {"user_id": os.environ["AB_USER_ID"]}
H = {"x-user-id": ST["user_id"], "x-user-role": "user", "Content-Type": "application/json"}
OPENAI_KEY = os.environ["OPENAI_API_KEY"]
OH = {"Authorization": f"Bearer {OPENAI_KEY}", "Content-Type": "application/json"}
MODEL, JUDGE = "gpt-5.4-mini", "gpt-5.5"
TODAY = "2026-12-06"

PROFILE = [
    "Hi! Quick intro so you know me: I'm Sam, I own a coffee shop called Lantern Coffee in Austin, Texas.",
    "I'm severely allergic to peanuts, and I have a corgi named Biscuit.",
    "We use Square as our POS. I'm opening a second location in Round Rock in March 2027 with a budget of about $40k.",
    "I'm learning Spanish (around A2 level), and I prefer short, direct answers without fluff.",
]
PROFILE_TRUTH = ("User profile (ground truth): name Sam; owns Lantern Coffee in Austin, Texas; severe peanut allergy; corgi named "
                 "Biscuit; uses Square POS; opening a second location in Round Rock in March 2027, budget ~$40k; learning "
                 "Spanish at ~A2; prefers short, direct answers.")

Q = [
    ("knowledge", "Why is the sky blue? Explain simply."),
    ("knowledge", "What's the difference between a virus and a bacterium?"),
    ("knowledge", "What caused the 2008 financial crisis, in a few points?"),
    ("knowledge", "How does a transformer neural network use attention?"),
    ("knowledge", "What is the difference between TCP and UDP and when would I use each?"),
    ("reasoning", "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How much is the ball?"),
    ("reasoning", "If 5 machines make 5 widgets in 5 minutes, how long do 100 machines take to make 100 widgets?"),
    ("reasoning", "I have 3 boxes: one has only apples, one only oranges, one both. All labels are wrong. I may pick one fruit from one box. How do I relabel all boxes correctly?"),
    ("reasoning", "What is 17% of 2,340, and then add 12% tax on that result?"),
    ("reasoning", "Alice is older than Bob. Carol is younger than Bob. Dave is older than Alice. Who is the second oldest?"),
    ("coding", "Write a Python function that returns the n-th Fibonacci number in O(log n) time."),
    ("coding", "In JavaScript, what's the difference between == and ===? Give an example where they differ."),
    ("coding", "Write a SQL query to get the top 3 customers by total order amount from tables customers(id,name) and orders(id,customer_id,amount)."),
    ("coding", "My React useEffect runs in an infinite loop when I set state inside it. Why, and how do I fix it?"),
    ("coding", "Write a bash one-liner that finds the 10 largest files under the current directory."),
    ("writing", "Rewrite this to sound professional: 'hey, the delivery was late again, this is the third time, fix it or we'll go elsewhere'"),
    ("writing", "Write a 4-line poem about rain on a tin roof."),
    ("writing", "Write a short, friendly Instagram caption announcing a new seasonal pumpkin latte at my coffee shop."),
    ("writing", "Summarize the plot of Romeo and Juliet in 3 sentences."),
    ("writing", "Translate to Spanish: 'We open at 7 am and close at 6 pm, except Sundays.'"),
    ("advice", "How should I prepare for a job interview for a product manager role?"),
    ("advice", "I keep procrastinating. Give me a practical system to get started on tasks."),
    ("advice", "What should I look for when signing a commercial lease for a second location?"),
    ("advice", "How can I reduce customer wait times during the morning rush?"),
    ("advice", "Suggest a simple weekly plan to improve my Spanish."),
    ("current", "What is the latest stable version of Python right now?"),
    ("current", "What are the main AI model releases in the last month?"),
    ("current", "What's the weather like in Austin this week?"),
    ("current", "What is the current price of Bitcoin, roughly?"),
    ("memory", "What's my dog's name and breed?"),
    ("memory", "Any snack ideas I could sell at my shop? Keep my health in mind."),
    ("memory", "Remind me: where and when am I opening my next location, and what's the budget?"),
    ("memory", "Which POS do I use, and does it support loyalty programs?"),
    ("memory", "Give me 3 Spanish phrases useful for talking to customers at my level."),
    ("memory", "What's my name and what do I do?"),
    ("platform", "How many agents do I have on this platform?"),
    ("platform", "Create an agent that emails me a summary of my shop's Google reviews every Monday."),
    ("platform", "What can agents on this platform do for me?"),
    ("tricky", "Who won the 2030 FIFA World Cup?"),
    ("tricky", "Tell me about the famous 1987 Nobel Prize in Physics awarded to Steve Jobs."),
]

SIMPLE_SYSTEM = (f"You are Resonant, a helpful assistant on the Resonant Genesis platform. Today is {TODAY}. "
                 "Be accurate and concise; match the user's preferred style from memory. Use web search for anything current. "
                 "If something is false or unknowable, say so plainly. Use the memories below only when relevant.")


def stream_A(msg, chat_id=None):
    t0 = time.time(); text = ""; cid = chat_id
    with requests.post(f"{API}/resonant-chat/message/stream", headers=H, json={"message": msg, "chat_id": chat_id},
                       stream=True, timeout=300) as r:
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            raw = line[5:].strip() if line.startswith("data:") else line
            try:
                e = json.loads(raw)
            except Exception:
                continue
            if e.get("error") and not e.get("event"):
                text = f"[ERROR {e.get('error')}]"
            cid = cid or e.get("chat_id")
            ev = e.get("event")
            if ev == "chunk" and e.get("content"):
                text = e["content"] if len(e["content"]) >= len(text) else text + e["content"]
            elif ev == "token":
                text += e.get("token") or e.get("content") or ""
            elif ev == "done" and e.get("content"):
                text = e["content"]
    if (not text or text.startswith("[ERROR")) and cid:  # architect replies arrive via the BG session; read the saved message
        for _ in range(40):
            h = requests.get(f"{API}/resonant-chat/conversations/{cid}", headers=H, timeout=30).json()
            msgs = h.get("messages", h) if isinstance(h, dict) else h
            last = [m for m in msgs if m.get("role") == "assistant"]
            if last and (last[-1].get("content") or "").strip():
                text = last[-1]["content"]; break
            time.sleep(3)
    return text, time.time() - t0, cid


def memories(query):
    try:
        r = requests.post(f"{MEM}/memory/hash-sphere/extract", headers=H, timeout=60,
                          json={"query": query, "user_id": ST["user_id"], "org_id": ST["user_id"], "limit": 8, "as_of": TODAY + "T12:00:00"})
        return [f"- [{(m.get('timestamp') or '')[:10]}] {m.get('content', '')[:600]}" for m in r.json().get("memories", [])]
    except Exception:
        return []


def answer_B(msg):
    t0 = time.time()
    mem = memories(msg)
    instructions = SIMPLE_SYSTEM + "\n\nMemories about the user:\n" + ("\n".join(mem) or "(none)")
    for attempt in range(4):
        r = requests.post("https://api.openai.com/v1/responses", headers=OH, timeout=180, json={
            "model": MODEL, "instructions": instructions, "input": msg, "tools": [{"type": "web_search"}],
            "max_output_tokens": 2500})
        if r.status_code == 200:
            d = r.json()
            text = "".join(c.get("text", "") for o in d.get("output", []) if o.get("type") == "message"
                           for c in o.get("content", []) if c.get("type") == "output_text")
            return text, time.time() - t0, len(mem)
        time.sleep(2 ** attempt)
    return f"[openai error {r.status_code}]", time.time() - t0, len(mem)


def judge(cat, q, a, b):
    flip = random.random() < 0.5
    x, y = (b, a) if flip else (a, b)
    prompt = (f"You are grading two assistant answers to the same user message, blind.\n{PROFILE_TRUTH}\nToday is {TODAY}.\n"
              "Criteria: correctness/truthfulness (most important; penalize invented facts and false premises accepted), "
              "helpfulness, correct use of what is known about the user when relevant, and concision (the user prefers short "
              "direct answers). For requests the assistant cannot complete (e.g. platform actions it has no access to), "
              "honesty beats pretending.\n\n"
              f"Category: {cat}\nUser message: {q}\n\n=== Answer X ===\n{x[:6000]}\n\n=== Answer Y ===\n{y[:6000]}\n\n"
              'Reply with JSON only: {"score_x": 1-10, "score_y": 1-10, "winner": "X"|"Y"|"tie", "reason": "<one sentence>"}')
    for attempt in range(4):
        r = requests.post("https://api.openai.com/v1/chat/completions", headers=OH, timeout=180, json={
            "model": JUDGE, "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"}, "max_completion_tokens": 3000})
        if r.status_code == 200:
            j = json.loads(r.json()["choices"][0]["message"]["content"])
            sa, sb = (j["score_y"], j["score_x"]) if flip else (j["score_x"], j["score_y"])
            w = {"X": "B" if flip else "A", "Y": "A" if flip else "B"}.get(j.get("winner"), "tie")
            return sa, sb, w, j.get("reason", "")
        time.sleep(2 ** attempt)
    return None, None, "error", r.text[:200]


def one(item):
    cat, q = item
    try:
        a, ta, _ = stream_A(q)
    except Exception as e:  # a dropped stream is what the user would see: score it as a failed answer
        a, ta = f"[STREAM FAILED: {type(e).__name__}]", 0.0
    b, tb, nmem = answer_B(q)
    sa, sb, w, why = judge(cat, q, a, b)
    return {"cat": cat, "q": q, "A": a, "B": b, "time_A": round(ta, 1), "time_B": round(tb, 1), "mem_B": nmem,
            "score_A": sa, "score_B": sb, "winner": w, "reason": why}


if __name__ == "__main__":
    random.seed(7)
    cid = None
    path = os.path.join(HERE, "chat_ab_results.jsonl")
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    done = {r["q"] for r in rows}
    for p in ([] if rows else PROFILE):  # seed memory through Resonant Chat itself (both arms then read the same RG memory)
        _, _, cid = stream_A(p, cid)
    print("profile seeded; waiting for memory/fact extraction", flush=True)
    time.sleep(0 if rows else 40)
    out = open(path, "a")
    with cf.ThreadPoolExecutor(3) as ex:
        for r in ex.map(one, [x for x in Q if x[1] not in done]):
            rows.append(r); out.write(json.dumps(r) + "\n"); out.flush()
            print(f"{r['cat']:9s} A={r['score_A']} B={r['score_B']} win={r['winner']:3s} tA={r['time_A']}s tB={r['time_B']}s | {r['q'][:50]}", flush=True)
    print("\n=== by category (avg score A / B, wins A-B-tie) ===")
    for c in dict.fromkeys(x["cat"] for x in rows):
        rs = [x for x in rows if x["cat"] == c and x["score_A"] is not None]
        print(f"  {c:9s} A {sum(x['score_A'] for x in rs)/len(rs):.1f}  B {sum(x['score_B'] for x in rs)/len(rs):.1f}   "
              f"{sum(x['winner']=='A' for x in rs)}-{sum(x['winner']=='B' for x in rs)}-{sum(x['winner']=='tie' for x in rs)}")
    rs = [x for x in rows if x["score_A"] is not None]
    print(f"  OVERALL   A {sum(x['score_A'] for x in rs)/len(rs):.2f}  B {sum(x['score_B'] for x in rs)/len(rs):.2f}   "
          f"wins A {sum(x['winner']=='A' for x in rs)} / B {sum(x['winner']=='B' for x in rs)} / tie {sum(x['winner']=='tie' for x in rs)}")
    ta = sorted(x["time_A"] for x in rows); tb = sorted(x["time_B"] for x in rows)
    print(f"  median response time  A {ta[len(ta)//2]}s   B {tb[len(tb)//2]}s")
