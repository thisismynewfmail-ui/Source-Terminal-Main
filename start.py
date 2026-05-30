#!/usr/bin/env python3
"""AutoType v2.0 — OpenAI-compatible LLM chat terminal.  Run:  python start.py"""
import json,threading,webbrowser,time,sys,os,uuid,glob,socket
from datetime import datetime

try:
    from flask import Flask,render_template,request,jsonify,Response,stream_with_context,send_from_directory
except ImportError:
    os.system(f"{sys.executable} -m pip install flask requests jinja2 --quiet")
    from flask import Flask,render_template,request,jsonify,Response,stream_with_context,send_from_directory
try: import requests as R
except ImportError:
    os.system(f"{sys.executable} -m pip install requests --quiet"); import requests as R

import llm_engine as LE  # OpenAI-compatible engine: sampling, context cropping, think parsing

BASE=os.path.dirname(os.path.abspath(__file__))
app=Flask(__name__)
DATA=os.path.join(BASE,"data");PRESETS=os.path.join(DATA,"presets");CHATS=os.path.join(DATA,"chats")
ACTIVE_ID_P=os.path.join(DATA,"active_id.txt");CUSTOM_P=os.path.join(DATA,"customization.json")
SETTINGS_P=os.path.join(DATA,"settings.json")  # persisted connection + sampler settings
IMAGES=os.path.join(BASE,"images")
for d in [PRESETS,CHATS,IMAGES,os.path.join(DATA,"memory")]: os.makedirs(d,exist_ok=True)

_ltm=None
def get_ltm():
    global _ltm
    if _ltm is None:
        try: from memory import LongTermMemory; _ltm=LongTermMemory()
        except ImportError:
            os.system(f"{sys.executable} -m pip install sentence-transformers --quiet --break-system-packages 2>/dev/null || {sys.executable} -m pip install sentence-transformers --quiet")
            from memory import LongTermMemory; _ltm=LongTermMemory()
    return _ltm

# Sampler/generation parameter definitions + connection defaults live in the
# OpenAI-compatible engine module so the pure logic stays testable.
PD=LE.PARAM_DEFS
CFG=dict(LE.DEFAULT_CFG)
# PO = user param overrides (key -> value). MDFL kept empty: OpenAI endpoints
# expose no per-model default params to import, unlike the old Ollama Modelfile.
PO,MDFL={},{}
# Connection/behaviour keys persisted + accepted on /api/config (strings).
CFG_STR_KEYS=("base_url","api_key","model","username","system_prompt","chat_template")
CFG_BOOL_KEYS=("think_enabled","think_visible","show_stats","render_template_locally","is_thinking_model")

THEMES={
 "ss2":{"--g":"#6688cc","--gd":"#3a4a7a","--gk":"#1e2844","--bg":"#06060e","--bgp":"#0a0e1a","--bgi":"#080912","--bd":"#1a2040","--r":"#cc2233","--c":"#5577bb","--o":"#7799dd","--p":"#8888cc","--mem":"#5599dd","--ri":"#cc2233","--accent":"#4466aa","label":"System Shock 2"},
 "shodan":{"--g":"#cc3344","--gd":"#772233","--gk":"#3a1122","--bg":"#0a0408","--bgp":"#0e0812","--bgi":"#0a0610","--bd":"#2a0a1a","--r":"#ff2244","--c":"#cc4466","--o":"#ff4466","--p":"#aa3355","--mem":"#dd4477","--ri":"#ff2244","--accent":"#aa2244","label":"SHODAN"},
 "trioptimum":{"--g":"#7766cc","--gd":"#4433aa","--gk":"#221a55","--bg":"#060410","--bgp":"#0a0818","--bgi":"#080614","--bd":"#1a1440","--r":"#cc2233","--c":"#6655bb","--o":"#8877dd","--p":"#9988ee","--mem":"#7766dd","--ri":"#cc2233","--accent":"#5544aa","label":"Tri-Optimum"},
 "xerxes":{"--g":"#44cc88","--gd":"#227744","--gk":"#114422","--bg":"#040a06","--bgp":"#060e0a","--bgi":"#050c08","--bd":"#0a2a1a","--r":"#cc2233","--c":"#44bb77","--o":"#66dd99","--p":"#55cc88","--mem":"#44ddaa","--ri":"#cc2233","--accent":"#33aa66","label":"XERXES"},
 "gits":{"--g":"#00ffaa","--gd":"#007755","--gk":"#003322","--bg":"#020a08","--bgp":"#041210","--bgi":"#010806","--bd":"#0a3a2a","--r":"#cc2233","--c":"#00ffdd","--o":"#44ffaa","--p":"#00ccff","--mem":"#22ddff","--ri":"#cc2233","--accent":"#009977","label":"Ghost in the Shell"},
 "edgerunner":{"--g":"#ff0055","--gd":"#880033","--gk":"#440018","--bg":"#08020a","--bgp":"#0e0410","--bgi":"#060108","--bd":"#3a0a2a","--r":"#ff2244","--c":"#ff0088","--o":"#ff3300","--p":"#cc00ff","--mem":"#ff44cc","--ri":"#ff2244","--accent":"#cc0044","label":"Edgerunner"},
 "event0":{"--g":"#ffcc00","--gd":"#886600","--gk":"#443300","--bg":"#0a0800","--bgp":"#100e04","--bgi":"#080600","--bd":"#3a2a0a","--r":"#cc2233","--c":"#ffdd44","--o":"#ff9900","--p":"#ffaa44","--mem":"#ffbb00","--ri":"#cc2233","--accent":"#aa8800","label":"Event[0]"},
 "alien":{"--g":"#39ff14","--gd":"#1a8a0a","--gk":"#0d4a06","--bg":"#040804","--bgp":"#061006","--bgi":"#020602","--bd":"#1a3a1a","--r":"#cc2233","--c":"#00cc44","--o":"#88cc00","--p":"#66ff44","--mem":"#44ff88","--ri":"#cc2233","--accent":"#22aa11","label":"Alien"},
 "venture":{"--g":"#ff6600","--gd":"#993300","--gk":"#4a1a00","--bg":"#0a0400","--bgp":"#100800","--bgi":"#080200","--bd":"#3a1a0a","--r":"#ff2222","--c":"#ff8844","--o":"#ffaa00","--p":"#ff4400","--mem":"#ffcc44","--ri":"#ff2222","--accent":"#cc5500","label":"Venture Bros"},
 "ice":{"--g":"#88ccff","--gd":"#446688","--gk":"#223344","--bg":"#020608","--bgp":"#040a10","--bgi":"#010408","--bd":"#1a2a3a","--r":"#cc2233","--c":"#44ddff","--o":"#88aaff","--p":"#6688ff","--mem":"#44aaff","--ri":"#cc2233","--accent":"#4488cc","label":"Ice"},
 "mono":{"--g":"#cccccc","--gd":"#666666","--gk":"#333333","--bg":"#080808","--bgp":"#0e0e0e","--bgi":"#050505","--bd":"#2a2a2a","--r":"#cc2233","--c":"#aaaaaa","--o":"#999999","--p":"#888888","--mem":"#aaaaaa","--ri":"#cc2233","--accent":"#888888","label":"Monochrome"},
 "soma":{"--g":"#5599ff","--gd":"#2a4488","--gk":"#152244","--bg":"#020408","--bgp":"#04080e","--bgi":"#010206","--bd":"#0a1a3a","--r":"#cc2233","--c":"#4488ff","--o":"#66aaff","--p":"#3366cc","--mem":"#4499ff","--ri":"#cc2233","--accent":"#3366bb","label":"SOMA"},
 "deusex":{"--g":"#ffaa22","--gd":"#aa6611","--gk":"#553308","--bg":"#080604","--bgp":"#0c0a06","--bgi":"#060402","--bd":"#2a1a0a","--r":"#cc2233","--c":"#ffcc44","--o":"#ddaa00","--p":"#ffbb33","--mem":"#eebb44","--ri":"#cc2233","--accent":"#cc8800","label":"Deus Ex"},
 "blade":{"--g":"#ff4488","--gd":"#882244","--gk":"#441122","--bg":"#060208","--bgp":"#0a040e","--bgi":"#040108","--bd":"#2a0a2a","--r":"#ff2244","--c":"#ff66aa","--o":"#cc44ff","--p":"#ff44cc","--mem":"#ee66ff","--ri":"#ff2244","--accent":"#cc3388","label":"Blade Runner"},
 "matrix":{"--g":"#00ff00","--gd":"#008800","--gk":"#004400","--bg":"#000800","--bgp":"#001000","--bgi":"#000400","--bd":"#003300","--r":"#cc2233","--c":"#00dd00","--o":"#00bb00","--p":"#44ff44","--mem":"#22ff66","--ri":"#cc2233","--accent":"#00aa00","label":"Matrix"},
 "nier":{"--g":"#e8dcc8","--gd":"#8a7a66","--gk":"#4a4030","--bg":"#0a0908","--bgp":"#0e0d0c","--bgi":"#080706","--bd":"#2a2520","--r":"#cc6644","--c":"#d4c8b4","--o":"#bbaa88","--p":"#c8b898","--mem":"#ddd0bb","--ri":"#cc6644","--accent":"#aa9978","label":"NieR"},
 "fallout":{"--g":"#44ff88","--gd":"#228844","--gk":"#114422","--bg":"#060a06","--bgp":"#0a100a","--bgi":"#040804","--bd":"#1a2a1a","--r":"#cc2233","--c":"#66ffaa","--o":"#88cc44","--p":"#44dd66","--mem":"#66ffbb","--ri":"#cc2233","--accent":"#33bb55","label":"Fallout"},
}

CUST_D={"llm_name":"AI","heading_mode":"text","heading_image":"images/heading.png","theme":"ss2",
    "nav_visible":True,"crt_effect":True,"sound_enabled":False,"pc_speaker":False,
    "brightness":100,"classic_steam":False}
def load_cust():
    d=dict(CUST_D)
    if os.path.exists(CUSTOM_P):
        try:
            with open(CUSTOM_P) as f: d.update(json.load(f))
        except: pass
    return d
def save_cust(d):
    with open(CUSTOM_P,"w") as f: json.dump(d,f,indent=2)
CUST=load_cust()

# ── Settings persistence ──────────────────────────────────────────
# Connection, behaviour and sampler overrides are saved to disk so the endpoint,
# model name, system prompt and sampler preset survive restarts.
def save_settings():
    try:
        with open(SETTINGS_P,"w") as f: json.dump({"cfg":CFG,"param_overrides":PO},f,indent=2)
    except Exception as e:
        print(f"[settings] save failed: {e}")
def load_settings():
    global PO
    if not os.path.exists(SETTINGS_P): return
    try:
        with open(SETTINGS_P) as f: d=json.load(f)
    except Exception: return
    for k,v in (d.get("cfg") or {}).items():
        if k in CFG: CFG[k]=v
    PO={k:v for k,v in (d.get("param_overrides") or {}).items() if k in PD}
load_settings()

# ══════════════════════════════════════════════════════════════════
# CHAT SYSTEM — Every chat is a file. Active ID tracked separately.
# ══════════════════════════════════════════════════════════════════
_chat_lock=threading.Lock()
_chat_version=0  # Bumps on any change, used for cross-window sync

def _chat_path(cid):
    return os.path.join(CHATS,f"{cid}.json")

def _read_chat(cid):
    """Read a chat file by ID. Returns dict or None."""
    p=_chat_path(cid)
    if not os.path.exists(p): return None
    try:
        with open(p) as f: return json.load(f)
    except: return None

def _write_chat(data):
    """Write chat data to its file. Always updates timestamp."""
    global _chat_version
    data["updated"]=datetime.now().isoformat()
    with _chat_lock:
        with open(_chat_path(data["id"]),"w") as f: json.dump(data,f)
        _chat_version+=1

def _get_active_id():
    """Get the currently active chat ID."""
    if os.path.exists(ACTIVE_ID_P):
        try:
            with open(ACTIVE_ID_P) as f: return f.read().strip()
        except: pass
    return None

def _set_active_id(cid):
    """Set the active chat ID."""
    with open(ACTIVE_ID_P,"w") as f: f.write(cid)

def _next_new_number():
    """Find next 'New N' number by scanning existing chat titles."""
    n=1
    for fp in glob.glob(os.path.join(CHATS,"*.json")):
        try:
            with open(fp) as f: d=json.load(f)
            title=d.get("title","")
            if title.startswith("New "):
                try: num=int(title[4:]); n=max(n,num+1)
                except: pass
        except: pass
    return n

def _create_new_chat():
    """Create a brand new chat file and set it active."""
    cid=uuid.uuid4().hex[:8]
    num=_next_new_number()
    data={"id":cid,"title":f"New {num}","model":CFG.get("model",""),
          "messages":[],"created":datetime.now().isoformat(),"updated":datetime.now().isoformat()}
    _write_chat(data)
    _set_active_id(cid)
    return data

def _ensure_active():
    """Ensure there's a valid active chat. Create one if not."""
    cid=_get_active_id()
    if cid:
        data=_read_chat(cid)
        if data: return data
    # No valid active chat — create one
    return _create_new_chat()

def _get_active():
    """Get active chat data. Always returns valid data."""
    return _ensure_active()

def _append_to_active(msg):
    """Append a message to the active chat and save immediately."""
    data=_get_active()
    data["messages"].append(msg)
    data["model"]=CFG.get("model","")
    _write_chat(data)

def _list_all_chats():
    """List all chat files, sorted by modification time (newest first)."""
    chats=[]
    for fp in sorted(glob.glob(os.path.join(CHATS,"*.json")),key=os.path.getmtime,reverse=True):
        try:
            with open(fp) as f: d=json.load(f)
            chats.append({"id":d["id"],"title":d.get("title","?"),"model":d.get("model",""),
                "updated":d.get("updated",""),"message_count":len(d.get("messages",[]))})
        except: pass
    return chats

# ── Helpers ───────────────────────────────────────────────────────
def eff(k):
    """Effective value of a sampler param: user override (PO) → engine default."""
    if k in PO: return PO[k]
    return PD[k]["default"]

def eff_all():
    return {k:eff(k) for k in PD}

# Stop-token escape helpers + think stripping delegate to the engine so there is
# a single source of truth (past reasoning must never re-enter the prompt).
_unescape=LE.unescape
_reescape=LE.reescape
strip_think=LE.strip_think

def build_sampler():
    """Effective sampler/generation params, ready to merge into the request body
    at the top level with the exact wording each backend expects."""
    return LE.build_sampler_params(eff_all())

def process_sys(sp):
    """Substitute <|DATE|> in the system prompt with a friendly current datetime."""
    if not sp: return sp
    now=datetime.now()
    h=now.strftime("%I:%M %p").lower().lstrip('0')
    day=now.day;suf="th" if 11<=day<=13 else {1:"st",2:"nd",3:"rd"}.get(day%10,"th")
    return sp.replace("<|DATE|>",f"{h} {now.strftime('%B')} {day}{suf}, {now.year}")

def get_lan_ip():
    try: s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);s.connect(("8.8.8.8",80));ip=s.getsockname()[0];s.close();return ip
    except: return "127.0.0.1"

def get_cfg_state():
    """Snapshot of the live config for presets (connection + toggles + overrides)."""
    return {"connection":{k:CFG[k] for k in ("base_url","api_key","model","username","system_prompt","context_size","crop_threshold","chat_template","render_template_locally")},
        "toggles":{k:CFG[k] for k in ("think_enabled","think_visible","show_stats","is_thinking_model")},"param_overrides":dict(PO)}

def apply_cfg_state(st):
    global PO
    for k,v in st.get("connection",{}).items():
        if k in CFG: CFG[k]=v
    for k,v in st.get("toggles",{}).items():
        if k in CFG: CFG[k]=v
    PO={k:v for k,v in st.get("param_overrides",{}).items() if k in PD}
    save_settings()

# ── Routes ────────────────────────────────────────────────────────
@app.route("/")
def index(): return render_template("index.html")
@app.route("/images/<path:fn>")
def serve_img(fn): return send_from_directory(IMAGES,fn)

@app.route("/api/models",methods=["GET"])
def api_models():
    """List models from the OpenAI-compatible endpoint (GET {base}/models)."""
    try: ids=LE.list_models(CFG["base_url"],CFG["api_key"])
    except Exception: ids=[]
    # Always surface the configured model name even if the server doesn't list it.
    if CFG.get("model") and CFG["model"] not in ids: ids=[CFG["model"]]+ids
    models=[{"name":mid,"is_thinking":LE.detect_thinking_model(mid)} for mid in ids]
    return jsonify({"models":models,"current":CFG["model"]})

@app.route("/api/select_model",methods=["POST"])
def api_select_model():
    """Set the active model name; auto-detect whether it's a thinking model."""
    n=(request.json.get("model","") or "").strip()
    CFG["model"]=n
    CFG["is_thinking_model"]=LE.detect_thinking_model(n)
    save_settings()
    return jsonify({"status":"ok","model":n,"model_defaults":{},
        "is_thinking_model":CFG["is_thinking_model"]})

@app.route("/api/test_connection",methods=["GET","POST"])
def api_test_connection():
    """Probe the endpoint for the 'TEST' button + connection indicator."""
    res=LE.test_connection(CFG["base_url"],CFG["api_key"])
    return (jsonify(res),200) if res["ok"] else (jsonify(res),503)

@app.route("/api/config",methods=["GET","POST"])
def api_config():
    if request.method=="GET":
        e,s={},{}
        for k in PD:
            v=eff(k)
            if k=="stop" and isinstance(v,list): e[k]=[_reescape(t) for t in v]
            else: e[k]=v
            s[k]="user" if k in PO else "default"
        return jsonify({**CFG,"params":e,"sources":s,"model_defaults":{},"param_defs":PD,
            "param_categories":LE.PARAM_CATEGORIES,
            "lan_ip":get_lan_ip(),"port":7865,"hostname":socket.gethostname()})
    data=request.json or {}
    for k in CFG_STR_KEYS:
        if k in data: CFG[k]=data[k]
    for k in CFG_BOOL_KEYS:
        if k in data: CFG[k]=bool(data[k])
    if "context_size" in data:
        try: CFG["context_size"]=max(256,int(data["context_size"]))
        except (TypeError,ValueError): pass
    if "crop_threshold" in data:
        try:
            ct=float(data["crop_threshold"])
            if ct>1: ct=ct/100.0  # accept either a percent (95) or a fraction (0.95)
            CFG["crop_threshold"]=min(1.0,max(0.05,ct))
        except (TypeError,ValueError): pass
    if "params" in data:
        PO.clear()
        for k,v in (data["params"] or {}).items():
            cv=LE.coerce_param(k,v)
            if cv is not None: PO[k]=cv
    save_settings()
    return jsonify({"status":"ok"})

@app.route("/api/reset_param",methods=["POST"])
def api_rp():
    k=request.json.get("key","");PO.pop(k,None);v=eff(k)
    if k=="stop" and isinstance(v,list): v=[_reescape(t) for t in v]
    save_settings()
    return jsonify({"status":"ok","effective":v})
@app.route("/api/reset_all_params",methods=["POST"])
def api_rap(): PO.clear();save_settings();return jsonify({"status":"ok"})

# Presets
@app.route("/api/presets",methods=["GET"])
def api_presets():
    ps=[]
    for fp in sorted(glob.glob(os.path.join(PRESETS,"*.json")),key=os.path.getmtime,reverse=True):
        try:
            with open(fp) as f: d=json.load(f)
            ps.append({"id":d["id"],"name":d["name"],"model":d.get("state",{}).get("connection",{}).get("model","")})
        except: pass
    return jsonify({"presets":ps})
@app.route("/api/presets/save",methods=["POST"])
def api_ps():
    n=request.json.get("name","").strip()
    if not n: return jsonify({"error":"Name needed"}),400
    pid=uuid.uuid4().hex[:8]
    with open(os.path.join(PRESETS,f"{pid}.json"),"w") as f:
        json.dump({"id":pid,"name":n,"state":get_cfg_state()},f,indent=2)
    return jsonify({"status":"ok"})
@app.route("/api/presets/load",methods=["POST"])
def api_pl():
    fp=os.path.join(PRESETS,f"{request.json.get('id','')}.json")
    if not os.path.exists(fp): return jsonify({"error":"Not found"}),404
    with open(fp) as f: apply_cfg_state(json.load(f).get("state",{}))
    return jsonify({"status":"ok"})
@app.route("/api/presets/delete",methods=["POST"])
def api_pdel():
    fp=os.path.join(PRESETS,f"{request.json.get('id','')}.json")
    if os.path.exists(fp): os.remove(fp)
    return jsonify({"status":"ok"})

# ══════════════════════════════════════════════════════════════════
# CHAT ROUTES — Simple and correct
# ══════════════════════════════════════════════════════════════════

@app.route("/api/active",methods=["GET"])
def api_active_get():
    """Get the active chat + version for rendering and sync."""
    data=_get_active()
    return jsonify({"chat":data,"version":_chat_version,"active_id":data["id"]})

@app.route("/api/active/poll",methods=["GET"])
def api_active_poll():
    """Lightweight sync check."""
    return jsonify({"version":_chat_version,"active_id":_get_active_id()})

@app.route("/api/active/new",methods=["POST"])
def api_active_new():
    """Start a new chat. Current chat is already saved (it's always a file)."""
    data=_create_new_chat()
    return jsonify({"status":"ok","chat":data,"version":_chat_version})

@app.route("/api/active/switch",methods=["POST"])
def api_active_switch():
    """Switch to a different chat by ID."""
    cid=request.json.get("id","")
    if not _read_chat(cid): return jsonify({"error":"Chat not found"}),404
    _set_active_id(cid)
    global _chat_version
    _chat_version+=1
    return jsonify({"status":"ok","version":_chat_version})

@app.route("/api/active/rename",methods=["POST"])
def api_active_rename():
    """Rename the active chat."""
    new_title=request.json.get("title","").strip()
    if not new_title: return jsonify({"error":"Title required"}),400
    data=_get_active()
    data["title"]=new_title
    _write_chat(data)
    return jsonify({"status":"ok","title":new_title,"version":_chat_version})

@app.route("/api/active/unsend",methods=["POST"])
def api_active_unsend():
    """Remove last user+assistant pair (or just last user msg)."""
    data=_get_active()
    msgs=data.get("messages",[])
    if not msgs: return jsonify({"status":"empty"})
    if msgs[-1].get("role")=="assistant":
        msgs.pop()
        if msgs and msgs[-1].get("role")=="user": msgs.pop()
    elif msgs[-1].get("role")=="user":
        msgs.pop()
    data["messages"]=msgs
    _write_chat(data)
    return jsonify({"status":"ok","version":_chat_version})


@app.route("/api/active/append",methods=["POST"])
def api_active_append():
    """Append an assistant message (used to save partial generation on stop)."""
    content=request.json.get("content","")
    thinking=request.json.get("thinking","")
    if not content and not thinking: return jsonify({"status":"empty"})
    _append_to_active({"role":"assistant","content":content,"thinking":thinking})
    return jsonify({"status":"ok","version":_chat_version})

@app.route("/api/active/edit",methods=["POST"])
def api_active_edit():
    """Edit a message at a specific index in the active chat."""
    idx=request.json.get("index")
    new_content=request.json.get("content","")
    if idx is None: return jsonify({"error":"Index required"}),400
    data=_get_active()
    msgs=data.get("messages",[])
    if idx<0 or idx>=len(msgs): return jsonify({"error":"Invalid index"}),400
    msgs[idx]["content"]=new_content
    data["messages"]=msgs
    _write_chat(data)
    return jsonify({"status":"ok","version":_chat_version})

@app.route("/api/active/regen",methods=["POST"])
def api_active_regen():
    """Regenerate from a message index. Truncates chat to just before the target
    user message and returns that message text so the frontend can re-send it."""
    idx=request.json.get("index")
    if idx is None: return jsonify({"error":"Index required"}),400
    data=_get_active()
    msgs=data.get("messages",[])
    if idx<0 or idx>=len(msgs): return jsonify({"error":"Invalid index"}),400
    # Find the user message to regenerate from
    if msgs[idx].get("role")=="user":
        user_idx=idx
    else:
        # Assistant message: find the preceding user message
        user_idx=None
        for i in range(idx-1,-1,-1):
            if msgs[i].get("role")=="user":
                user_idx=i;break
        if user_idx is None: return jsonify({"error":"No user message found"}),400
    user_text=msgs[user_idx]["content"]
    # Truncate: keep everything before the user message
    data["messages"]=msgs[:user_idx]
    _write_chat(data)
    return jsonify({"status":"ok","version":_chat_version,"message":user_text})

# ── Chat library operations ───────────────────────────────────────
@app.route("/api/chats",methods=["GET"])
def api_chats_list():
    return jsonify({"chats":_list_all_chats(),"active_id":_get_active_id()})

@app.route("/api/chats/rename",methods=["POST"])
def api_chats_rename():
    cid=request.json.get("id","")
    new_title=request.json.get("title","").strip()
    if not new_title: return jsonify({"error":"Title required"}),400
    data=_read_chat(cid)
    if not data: return jsonify({"error":"Not found"}),404
    data["title"]=new_title
    _write_chat(data)
    return jsonify({"status":"ok","version":_chat_version})

@app.route("/api/chats/duplicate",methods=["POST"])
def api_chats_dup():
    cid=request.json.get("id","")
    data=_read_chat(cid)
    if not data: return jsonify({"error":"Not found"}),404
    new_id=uuid.uuid4().hex[:8]
    data["id"]=new_id
    data["title"]=data.get("title","Chat")+" (copy)"
    data["created"]=datetime.now().isoformat()
    _write_chat(data)
    return jsonify({"status":"ok","id":new_id})

@app.route("/api/chats/delete",methods=["POST"])
def api_chats_del():
    cid=request.json.get("id","")
    fp=_chat_path(cid)
    if not os.path.exists(fp): return jsonify({"error":"Not found"}),404
    # If deleting the active chat, switch to a new one
    if _get_active_id()==cid:
        os.remove(fp)
        _create_new_chat()
    else:
        os.remove(fp)
    global _chat_version
    _chat_version+=1
    return jsonify({"status":"ok","version":_chat_version})

@app.route("/api/chats/export",methods=["POST"])
def api_chats_export():
    cid=request.json.get("id","")
    data=_read_chat(cid) or _get_active()
    lines=[f"# {data.get('title','Session')}",""]
    for m in data.get("messages",[]):
        lines.append(f"[{m.get('role','').upper()}]\n{strip_think(m.get('content',''))}\n")
    return jsonify({"text":"\n".join(lines)})

# ── Customization ─────────────────────────────────────────────────
@app.route("/api/customization",methods=["GET","POST"])
def api_cust():
    global CUST
    if request.method=="GET": return jsonify({**CUST,"themes":THEMES})
    data=request.json
    for k in ("llm_name","heading_mode","heading_image","theme"):
        if k in data: CUST[k]=data[k]
    for k in ("nav_visible","crt_effect","sound_enabled","pc_speaker","classic_steam"):
        if k in data: CUST[k]=bool(data[k])
    if "brightness" in data: CUST["brightness"]=int(data["brightness"])
    save_cust(CUST);return jsonify({"status":"ok"})

# ── Memory ────────────────────────────────────────────────────────
@app.route("/api/memory/stats",methods=["GET"])
def api_ms():
    ltm=get_ltm();s=ltm.get_stats()
    s["last_status"]=ltm.last_status
    s["last_interest"]=ltm.last_interest;s["last_action"]=ltm.last_action;s["config"]=ltm.config
    return jsonify(s)
@app.route("/api/memory/config",methods=["POST"])
def api_mc():
    ltm=get_ltm();data=request.json
    for k in ("enable_saving","enable_injection","dumb_mode"):
        if k in data: ltm.config[k]=bool(data[k])
    for k in ("interest_threshold","load_similarity_threshold"):
        if k in data: ltm.config[k]=float(data[k])
    for k in ("max_memories_to_fetch","memory_length_cutoff","min_pair_length"):
        if k in data: ltm.config[k]=int(data[k])
    ltm.save_config();return jsonify({"status":"ok"})
@app.route("/api/memory/list",methods=["GET"])
def api_ml(): return jsonify({"memories":get_ltm().list_memories()})
@app.route("/api/memory/delete",methods=["POST"])
def api_md(): get_ltm().delete_memory(request.json.get("id",0));return jsonify({"status":"ok"})
@app.route("/api/memory/reset",methods=["POST"])
def api_mr(): get_ltm().reset_all();return jsonify({"status":"ok"})
@app.route("/api/memory/export",methods=["GET"])
def api_me(): return jsonify({"text":get_ltm().export_text()})

# ══════════════════════════════════════════════════════════════════
# CHAT ENDPOINT — Context cutoff + auto-save
# ══════════════════════════════════════════════════════════════════
@app.route("/api/chat",methods=["POST"])
def api_chat():
    data=request.json;user_msg=(data.get("message","") or "").strip()
    if not user_msg: return jsonify({"error":"Empty"}),400
    if not CFG["model"]: return jsonify({"error":"No model set — open System ▸ Connection."}),400

    # Append user message immediately (auto-save)
    _append_to_active({"role":"user","content":user_msg})

    ltm=get_ltm()
    all_msgs=_get_active().get("messages",[])

    # ── Single system block: system prompt, then memories BELOW it ──
    # Memories go inside the SAME system message so that once the Jinja chat
    # template wraps it, they sit within the system-prompt tags (below the
    # system prompt) — never as a stray second system turn.
    sys_text=process_sys(CFG["system_prompt"]) or ""
    mem_inj=None;retrieved=[]
    if ltm.config["enable_injection"]:
        query_parts=[]
        # Query with the most recent pair: previous assistant reply + this user msg
        for m in reversed(all_msgs[:-1]):
            if m.get("role")=="assistant":
                query_parts.append(strip_think(m["content"])[:300]);break
        query_parts.append(strip_think(user_msg)[:300])
        mem_inj,retrieved=ltm.build_injection(" ".join(query_parts))
        if mem_inj:
            sys_text=(sys_text+"\n\n"+mem_inj).strip() if sys_text else mem_inj
    sys_msgs=[{"role":"system","content":sys_text}] if sys_text.strip() else []
    sys_tokens_est=LE.est_tokens(sys_text)+8

    # ── Context cropping: keep system + newest tail, drop oldest in the middle ──
    # Past <think> reasoning is stripped so it never re-enters the prompt.
    history=[]
    for msg in all_msgs:
        c=msg["content"]
        if msg["role"]=="assistant": c=strip_think(c)
        history.append({"role":msg["role"],"content":c})
    kept,dropped,used=LE.crop_history_to_context(
        history,CFG["context_size"],CFG["crop_threshold"],sys_tokens_est)

    # Username: tag the human's turns so the model knows who is speaking.
    uname=CFG.get("username") or "User"
    api_msgs=list(sys_msgs)
    for m in kept:
        mm={"role":m["role"],"content":m["content"]}
        if m["role"]=="user": mm["name"]=uname
        api_msgs.append(mm)

    sampler=build_sampler()
    think_on=CFG["think_enabled"]

    def gen():
        mem_action=f"injected:{len(retrieved)}" if retrieved else ("no_match" if ltm.config["enable_injection"] else "inject_off")
        try:
            yield f"data: {json.dumps({'mem_inject':mem_action,'mem_count':len(retrieved),'ctx_msgs':len(kept),'ctx_total':len(all_msgs),'ctx_dropped':dropped})}\n\n"
            t0=None;fc='';ft='';stats={}
            for ev in LE.stream_chat(CFG,sampler,api_msgs,think_enabled=think_on):
                et=ev["type"]
                if et=="error":
                    yield f"data: {json.dumps({'error':ev['error']})}\n\n";return
                elif et=="think_start":
                    t0=time.time();yield f"data: {json.dumps({'think_start':True})}\n\n"
                elif et=="thinking":
                    ft+=ev["text"];yield f"data: {json.dumps({'thinking':ev['text'],'think_len':len(ft)})}\n\n"
                elif et=="think_end":
                    dur=round(time.time()-t0,1) if t0 else 0
                    yield f"data: {json.dumps({'think_end':True,'think_duration':dur})}\n\n"
                elif et=="token":
                    fc+=ev["text"];yield f"data: {json.dumps({'token':ev['text']})}\n\n"
                elif et=="final":
                    fc=ev["content"] if ev.get("content") else fc
                    ft=ev["thinking"] if ev.get("thinking") else ft
                    stats=ev.get("stats") or {}
            # Store assistant turn (thinking kept separately; it is stripped from
            # history on the next send so past reasoning never re-enters context).
            _append_to_active({"role":"assistant","content":fc,"thinking":ft})
            yield f"data: {json.dumps({'done':True,'stats':stats,'version':_chat_version})}\n\n"
            if (ltm.config["enable_saving"] or ltm.config.get("dumb_mode")) and fc:
                ltm.evaluate_and_store(user_msg, fc)
                yield f"data: {json.dumps({'mem_save':ltm.last_action,'mem_interest':ltm.last_interest})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error':str(e)})}\n\n"
    return Response(stream_with_context(gen()),mimetype="text/event-stream")

# ══════════════════════════════════════════════════════════════════
# SPEECH ROUTES — TTS only (STT removed)
# ══════════════════════════════════════════════════════════════════
_speech_cfg = None
def get_speech_cfg():
    global _speech_cfg
    if _speech_cfg is None:
        try:
            from speech import load_speech_config
            _speech_cfg = load_speech_config()
        except: _speech_cfg = {}
    return _speech_cfg

@app.route("/api/speech/config", methods=["GET","POST"])
def api_speech_config():
    global _speech_cfg
    if request.method == "GET":
        return jsonify(get_speech_cfg())
    data = request.json
    cfg = get_speech_cfg()
    for k in ("tts_enabled","tts_auto_speak"):
        if k in data: cfg[k] = bool(data[k])
    if "tts_voice" in data: cfg["tts_voice"] = str(data["tts_voice"])
    for k in ("tts_rate","tts_volume"):
        if k in data: cfg[k] = int(data[k])
    _speech_cfg = cfg
    try:
        from speech import save_speech_config
        save_speech_config(cfg)
    except: pass
    return jsonify({"status":"ok"})

@app.route("/api/speech/tts", methods=["POST"])
def api_speech_tts():
    try:
        from speech import speak_to_wav
        text = request.json.get("text", "").strip()
        if not text:
            return jsonify({"error":"No text"}), 400
        cfg = get_speech_cfg()
        wav = speak_to_wav(text, cfg)
        if wav:
            return Response(wav, mimetype="audio/wav")
        return jsonify({"error":"TTS generation failed"}), 500
    except ImportError as e:
        return jsonify({"error": f"pyttsx3 not installed: {e}"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/speech/voices", methods=["GET"])
def api_speech_voices():
    try:
        from speech import get_tts_voices
        return jsonify({"voices": get_tts_voices()})
    except Exception as e:
        return jsonify({"voices": [], "error": str(e)})

@app.route("/api/health",methods=["GET"])
def api_health():
    """Connection indicator: probe the OpenAI-compatible endpoint (GET {base}/models)."""
    res=LE.test_connection(CFG["base_url"],CFG["api_key"],timeout=3)
    body={"status":"connected" if res["ok"] else "disconnected","connected":res["ok"],
        "models":len(res.get("models",[])),"error":res.get("error","")}
    return (jsonify(body),200) if res["ok"] else (jsonify(body),503)

if __name__=="__main__":
    port=7865;lan=get_lan_ip()
    _ensure_active()  # Ensure an active chat exists on startup
    print(f"\n\033[36m  AutoType v2.0 — OpenAI-compatible\033[0m\n"
          f"  Endpoint: {CFG['base_url']}  (model: {CFG['model'] or 'unset'})\n"
          f"  Local:    http://localhost:{port}\n  Network:  http://{lan}:{port}\n")
    threading.Thread(target=lambda:get_ltm(),daemon=True).start()
    threading.Thread(target=lambda:(time.sleep(1.5),webbrowser.open(f"http://localhost:{port}")),daemon=True).start()
    app.run(host="0.0.0.0",port=port,debug=False)
