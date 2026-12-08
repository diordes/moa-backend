"""
MoA Backend — Vercel Serverless Function
Crida les APIs de les IAs i retorna streaming SSE.
Les API keys venen del frontend (localStorage de l'usuari).
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler

# ============================================================
# HELPERS
# ============================================================
def build_messages(history, prompt):
    msgs = []
    for h in (history or [])[-6:]:
        msgs.append({"role": "user", "content": h["user"]})
        msgs.append({"role": "assistant", "content": h["assistant"]})
    msgs.append({"role": "user", "content": prompt})
    return msgs


def call_openai_compat(api_key, base_url, model, prompt, temp=0.7, history=None):
    import urllib.request
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = json.dumps({
        "model": model,
        "messages": build_messages(history, prompt),
        "temperature": temp,
        "max_tokens": 2048,
    }).encode()
    req = urllib.request.Request(f"{base_url}/chat/completions", data=body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"]
    except Exception as e:
        return f"[Error: {e}]"


def call_gemini(api_key, model, prompt, temp=0.7, history=None):
    import urllib.request
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = json.dumps({
        contents_arr = []
    for h in (history or [])[-6:]:
        contents_arr.append({"role": "user", "parts": [{"text": h["user"]}]})
        contents_arr.append({"role": "model", "parts": [{"text": h["assistant"]}]})
    contents_arr.append({"role": "user", "parts": [{"text": prompt}]})
    _x = contents_arr  # used below
    body = None  # reset
    body = json.dumps({
        "contents": contents_arr,
        "generationConfig": {"temperature": temp, "maxOutputTokens": 2048}
    }).encode()
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read())
            return data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as e:
        return f"[Error Gemini: {e}]"


def call_claude(api_key, model, prompt, temp=0.7, history=None):
    import urllib.request
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    body = json.dumps({
        "model": model,
        "max_tokens": 2048,
        "temperature": temp,
        "messages": build_messages(history, prompt),
    }).encode()
    req = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read())
            return data["content"][0]["text"]
    except Exception as e:
        return f"[Error Claude: {e}]"


# ============================================================
# CATALEG
# ============================================================
CATALEG = {
    "gpt-oss-120b":  {"provider": "groq",      "model": "openai/gpt-oss-120b",          "base": "https://api.groq.com/openai/v1", "icon": "[G]", "nom": "GPT-OSS 120B",    "tier": "gran"},
    "qwen-27b":      {"provider": "groq",      "model": "qwen/qwen3.6-27b",             "base": "https://api.groq.com/openai/v1", "icon": "[Q]", "nom": "Qwen 27B",        "tier": "mitja"},
    "deepseek-r1":   {"provider": "groq",      "model": "deepseek-r1-distill-llama-70b", "base": "https://api.groq.com/openai/v1", "icon": "[D]", "nom": "DeepSeek R1",     "tier": "gran"},
    "gemini-flash":  {"provider": "gemini",    "model": "gemini-2.5-flash",              "icon": "[Gm]", "nom": "Gemini Flash",   "tier": "mitja"},
    "gemini-pro":    {"provider": "gemini",    "model": "gemini-2.5-pro",                "icon": "[Gm]", "nom": "Gemini Pro",     "tier": "gran"},
    "claude-opus":   {"provider": "anthropic", "model": "claude-opus-4-6",               "icon": "[C]", "nom": "Claude Opus",    "tier": "premium"},
    "claude-sonnet": {"provider": "anthropic", "model": "claude-sonnet-4-5-20250929",      "icon": "[C]", "nom": "Claude Sonnet 4.5",  "tier": "gran"},
    "gpt-4o":        {"provider": "openai",    "model": "gpt-4o",                        "base": "https://api.openai.com/v1", "icon": "[O]", "nom": "GPT-4o",   "tier": "premium"},
    "grok-3":        {"provider": "xai",       "model": "grok-3",                        "base": "https://api.x.ai/v1",       "icon": "[X]", "nom": "Grok 3",    "tier": "premium"},
    "grok-mini":     {"provider": "xai",       "model": "grok-3-mini",                   "base": "https://api.x.ai/v1",       "icon": "[X]", "nom": "Grok Mini",  "tier": "mitja"},
}


def get_available(keys):
    available = {}
    for k, v in CATALEG.items():
        if v["provider"] == "groq" and keys.get("groq"): available[k] = v
        elif v["provider"] == "gemini" and keys.get("gemini"): available[k] = v
        elif v["provider"] == "anthropic" and keys.get("claude"): available[k] = v
        elif v["provider"] == "openai" and keys.get("openai"): available[k] = v
        elif v["provider"] == "xai" and keys.get("xai"): available[k] = v
    return available


def classify(keys, prompt):
    if not keys.get("groq"):
        return "mitjana"
    result = call_openai_compat(
        keys["groq"], "https://api.groq.com/openai/v1", "qwen/qwen3.6-27b",
        f'Classifica en UNA sola paraula: simple, mitjana o complexa.\n\n- simple: fets concrets, localitzacions, dates, definicions curtes, traduccions. Ex: "on es Barcelona", "quant fa 2+2", "qui va pintar la Mona Lisa"\n- mitjana: explicacions, comparacions, consells, resums. Ex: "explica la relativitat", "compara Python vs Java"\n- complexa: estrategia, analisi profunda, multiples passos. Ex: "dissenya un pla de negoci"\n\nPregunta: "{prompt}"\n\nCategoria:',
        temp=0
    )
    for cat in ["simple", "mitjana", "complexa"]:
        if cat in result.lower():
            return cat
    return "mitjana"


def select_team(complexity, available):
    keys_set = set(available.keys())
    if complexity == "simple":
        for p in ["qwen-27b", "gemini-flash", "claude-sonnet"]:
            if p in keys_set:
                return {"models": [p], "rounds": 1, "aggregate": False}
        return {"models": list(keys_set)[:1], "rounds": 1, "aggregate": False}
    elif complexity == "mitjana":
        team = []
        for p in ["gpt-oss-120b", "gemini-flash", "grok-mini", "claude-sonnet"]:
            if p in keys_set and len(team) < 4:
                provs = [CATALEG[t]["provider"] for t in team]
                if CATALEG[p]["provider"] not in provs:
                    team.append(p)
        agg = "grok-mini" if "grok-mini" in keys_set else ("gpt-oss-120b" if "claude-sonnet" in keys_set else (team[0] if team else list(keys_set)[0]))
        return {"models": team or list(keys_set)[:2], "rounds": 1, "aggregate": True, "aggregator": agg}
    else:
        team = []
        for p in ["gpt-oss-120b", "deepseek-r1", "gemini-flash", "claude-opus", "grok-3", "gemini-pro"]:
            if p in keys_set and len(team) < 5:
                provs = [CATALEG[t]["provider"] for t in team]
                if CATALEG[p]["provider"] not in provs or len(team) < 3:
                    team.append(p)
        agg = team[0]
        for pref in ["gemini-flash", "claude-opus", "deepseek-r1"]:
            if pref in keys_set:
                agg = pref
                break
        return {"models": team or list(keys_set)[:3], "rounds": 2, "aggregate": True, "aggregator": agg}


def call_one(key, prompt, keys, temp=0.7, history=None):
    info = CATALEG[key]
    start = time.time()
    if info["provider"] in ("groq", "openai", "xai"):
        api_key = keys.get({"groq": "groq", "openai": "openai", "xai": "xai"}[info["provider"]])
        result = call_openai_compat(api_key, info["base"], info["model"], prompt, temp, history)
    elif info["provider"] == "gemini":
        result = call_gemini(keys["gemini"], info["model"], prompt, temp, history)
    elif info["provider"] == "anthropic":
        result = call_claude(keys["claude"], info["model"], prompt, temp, history)
    else:
        result = "[?]"
    return {"key": key, "icon": info["icon"], "nom": info["nom"], "response": result, "time": round(time.time() - start, 1)}


# ============================================================
# HANDLER
# ============================================================
class handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        prompt = body.get("prompt", "")
        keys = body.get("keys", {})
        history = body.get("history", [])

        def sse(data):
            self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
            self.wfile.flush()

        try:
            available = get_available(keys)
            if not available:
                sse({"type": "error", "message": "Cap API key configurada"})
                return

            # Classify
            complexity = classify(keys, prompt)
            time.sleep(1)  # avoid Groq rate limit after classify
            plan = select_team(complexity, available)
            models = plan["models"]

            items = [{"icon": CATALEG[m]["icon"], "name": CATALEG[m]["nom"], "status": "working"} for m in models]
            sse({"type": "progress", "items": items})

            # Round 1
            results = []
            with ThreadPoolExecutor(max_workers=len(models)) as ex:
                futures = {ex.submit(call_one, md, prompt, keys, 0.7, history): i for i, md in enumerate(models)}
                for future in as_completed(futures):
                    idx = futures[future]
                    result = future.result()
                    results.append(result)
                    items[idx]["status"] = "done"
                    items[idx]["time"] = result["time"]
                    sse({"type": "progress", "items": items})

            # Round 2 (refinement) if complex
            if plan["rounds"] > 1:
                sse({"type": "meta", "text": f"Ronda 2 — refinant..."})
                items = [{"icon": CATALEG[m]["icon"], "name": CATALEG[m]["nom"], "status": "working"} for m in models]
                sse({"type": "progress", "items": items})

                refined = []
                def refine(mk, idx):
                    others = [r for i, r in enumerate(results) if i != idx]
                    ctx = "\n\n".join(f"### {r['nom']}:\n{r['response']}" for r in others)
                    ref_prompt = f'Pregunta: "{prompt}"\n\nAltres IAs:\n\n{ctx}\n\nMillora la teva resposta. Corregeix errors, incorpora punts nous.'
                    return call_one(mk, ref_prompt, keys, temp=0.5)

                with ThreadPoolExecutor(max_workers=len(models)) as ex:
                    futures = {ex.submit(refine, m, i): i for i, m in enumerate(models)}
                    for future in as_completed(futures):
                        idx = futures[future]
                        result = future.result()
                        refined.append(result)
                        items[idx]["status"] = "done"
                        items[idx]["time"] = result["time"]
                        sse({"type": "progress", "items": items})
                results = refined

            # Aggregate
            if plan.get("aggregate") and len(models) > 1:
                sse({"type": "meta", "text": "Sintetitzant resposta final..."})
                ctx = "\n\n".join(f"### {r['nom']}:\n{r['response']}" for r in results)
                agg_prompt = f'Pregunta: "{prompt}"\n\nRespostes:\n\n{ctx}\n\nSintetitza en UNA resposta final. Integra els millors punts. No mencionar que ve de multiples fonts.'
                final = call_one(plan["aggregator"], agg_prompt, keys, temp=0.3)
                sse({"type": "meta", "text": f"Complexitat: {complexity} | Models: {len(models)} | Temps total: {sum(r['time'] for r in results):.0f}s"})
                sse({"type": "result", "response": final["response"]})
            else:
                sse({"type": "result", "response": results[0]["response"]})

        except Exception as e:
            sse({"type": "error", "message": str(e)})
