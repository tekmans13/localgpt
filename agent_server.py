import os
import json
import subprocess
from typing import List, Dict, Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from dotenv import load_dotenv
from openai import OpenAI

# =====================
# Config OpenAI & app
# =====================

load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    print("⚠️  OPENAI_API_KEY manquant (mets-le dans .env ou dans ton environnement)")
client = OpenAI(api_key=API_KEY) if API_KEY else None

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# servir les fichiers statiques (UI)
app.mount("/static", StaticFiles(directory="static"), name="static")

# =====================
# Cible : repo jobpilot
# =====================

# JOBPILOT_DIR : soit variable d'environnement, soit ../jobpilot
JOBPILOT_DIR = os.getenv(
    "JOBPILOT_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "jobpilot"))
)

if not os.path.isdir(JOBPILOT_DIR):
    print(f"⚠️  JOBPILOT_DIR ne pointe pas vers un dossier valide : {JOBPILOT_DIR}")

IGNORED_DIRS = {".git", "venv", "__pycache__", ".idea", ".vscode", ".mypy_cache"}


def is_ignored(path: str) -> bool:
    rel = os.path.relpath(path, JOBPILOT_DIR)
    parts = rel.split(os.sep)
    return any(p in IGNORED_DIRS for p in parts)


# =====================
# Outils locaux
# =====================

def list_files() -> str:
    if not os.path.isdir(JOBPILOT_DIR):
        return f"[ERREUR] Dossier jobpilot introuvable : {JOBPILOT_DIR}"
    files = []
    for root, dirs, filenames in os.walk(JOBPILOT_DIR):
        dirs[:] = [d for d in dirs if d not in IGNORED_DIRS]
        for f in filenames:
            full = os.path.join(root, f)
            if is_ignored(full):
                continue
            rel = os.path.relpath(full, JOBPILOT_DIR)
            files.append(rel)
    return "\n".join(files)


def read_file(path: str) -> str:
    full = os.path.join(JOBPILOT_DIR, path)
    if not os.path.exists(full):
        return f"[ERREUR] Fichier introuvable : {path}"
    if os.path.isdir(full):
        return f"[ERREUR] {path} est un dossier."
    try:
        with open(full, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"[ERREUR] Lecture impossible : {e}"


def write_file(path: str, content: str) -> str:
    full = os.path.join(JOBPILOT_DIR, path)
    try:
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)
        return f"[OK] Fichier écrit : {path}"
    except Exception as e:
        return f"[ERREUR] Écriture impossible : {e}"


ALLOWED_GIT = {"status", "diff", "log"}


def run_git(args: List[str]) -> str:
    """
    Exécute des commandes git limitées pour l'agent (status, diff, log).
    """
    if not args or args[0] not in ALLOWED_GIT:
        return f"[ERREUR] Commande git non autorisée via tool : {' '.join(args)}"

    cmd = ["git", "-C", JOBPILOT_DIR] + args
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        out = res.stdout.strip()
        err = res.stderr.strip()
        if res.returncode != 0:
            return f"[GIT ERREUR]\nCommande: {' '.join(cmd)}\nCode: {res.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        return f"[GIT OK]\nCommande: {' '.join(cmd)}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    except Exception as e:
        return f"[ERREUR] Échec git : {e}"


def git_refresh() -> str:
    """
    git pull --rebase pour jobpilot (bouton Refresh).
    """
    cmd = ["git", "-C", JOBPILOT_DIR, "pull", "--rebase"]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        out = res.stdout.strip()
        err = res.stderr.strip()
        if res.returncode != 0:
            return f"[GIT ERREUR]\nCommande: {' '.join(cmd)}\nCode: {res.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        return f"[GIT OK] pull --rebase\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    except Exception as e:
        return f"[ERREUR] Échec git pull : {e}"


def git_commit_and_push(message: str) -> str:
    """
    git add -A, commit -m message, push.
    Appelé UNIQUEMENT via le bouton Commit explicite de l'utilisateur.
    """
    if not message.strip():
        return "[ERREUR] Message de commit vide."

    try:
        # Vérifier s'il y a des changements
        status = subprocess.run(
            ["git", "-C", JOBPILOT_DIR, "status", "--porcelain"],
            capture_output=True, text=True
        )
        if status.returncode != 0:
            return f"[GIT ERREUR] git status\n{status.stderr.strip()}"

        if not status.stdout.strip():
            return "[INFO] Aucun changement à committer."

        add_res = subprocess.run(
            ["git", "-C", JOBPILOT_DIR, "add", "-A"],
            capture_output=True, text=True
        )
        if add_res.returncode != 0:
            return f"[GIT ERREUR] git add -A\n{add_res.stderr.strip()}"

        commit_res = subprocess.run(
            ["git", "-C", JOBPILOT_DIR, "commit", "-m", message],
            capture_output=True, text=True
        )
        if commit_res.returncode != 0:
            return f"[GIT ERREUR] git commit\n{commit_res.stderr.strip()}"

        push_res = subprocess.run(
            ["git", "-C", JOBPILOT_DIR, "push"],
            capture_output=True, text=True
        )
        if push_res.returncode != 0:
            return f"[GIT ERREUR] git push\n{push_res.stderr.strip()}"

        return "[GIT OK] commit + push effectués."
    except Exception as e:
        return f"[ERREUR] Échec commit/push : {e}"


# =====================
# Tools pour le modèle
# =====================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_project_files",
            "description": "Lister les fichiers du projet jobpilot (chemins relatifs).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_project_file",
            "description": "Lire le contenu d'un fichier du projet jobpilot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Chemin relatif du fichier (ex: app.py, templates/dashboard.html)."
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_project_file",
            "description": "Écrire le contenu complet d'un fichier du projet jobpilot (écrase l'ancien).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Chemin relatif du fichier."},
                    "content": {"type": "string", "description": "Nouveau contenu complet."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_git_command",
            "description": "Exécuter une commande git limitée (status, diff, log) sur jobpilot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Liste des arguments git, ex: ['status'] ou ['diff', '--stat']",
                    }
                },
                "required": ["args"],
            },
        },
    },
]

SYSTEM_PROMPT = """
Tu es un agent ChatGPT local spécialisé dans le développement de l'application 'jobpilot'.

Contexte :
- Tu tournes dans un projet séparé 'localgpt', mais tu as accès au repo 'jobpilot'.
- Tu peux utiliser des tools pour lister, lire, modifier des fichiers du repo jobpilot,
  et voir son état git (status/diff/log).
- Tu NE dois PAS committer/pusher automatiquement via les tools : les commits se font
  uniquement quand l'utilisateur clique sur le bouton dédié dans l'interface.
- Quand tu modifies un fichier, réécris la version complète du fichier dans write_project_file
  (pas un diff patch).

Usage typique :
- Pour comprendre le projet : appelle list_project_files puis read_project_file.
- Pour modifier du code : explique brièvement ce que tu vas faire, puis appelle write_project_file
  avec le nouveau contenu complet.
"""


# =====================
# Moteur de chat avec tools
# =====================

def call_openai_with_tools(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not client:
        return {"role": "assistant", "content": "⚠️ OPENAI_API_KEY n'est pas configurée."}

    full_messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}] + messages

    while True:
        resp = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=full_messages,
            tools=TOOLS,
            tool_choice="auto",
        )

        msg = resp.choices[0].message

        if msg.tool_calls:
            tool_msgs = []
            for tool_call in msg.tool_calls:
                name = tool_call.function.name
                try:
                    args = json.loads(tool_call.function.arguments or "{}")
                except Exception:
                    args = {}

                print(f"[agent] Tool appelé : {name}({args})")

                if name == "list_project_files":
                    result = list_files()
                elif name == "read_project_file":
                    result = read_file(args.get("path", ""))
                elif name == "write_project_file":
                    result = write_file(args.get("path", ""), args.get("content", ""))
                elif name == "run_git_command":
                    result = run_git(args.get("args", []))
                else:
                    result = f"[ERREUR] Tool inconnu : {name}"

                tool_msgs.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": name,
                    "content": result,
                })

            # On ajoute le message assistant avec les tool_calls
            full_messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            })
            full_messages.extend(tool_msgs)
            continue
        else:
            return {
                "role": "assistant",
                "content": msg.content or "",
            }


# =====================
# Routes HTTP
# =====================

@app.get("/", response_class=HTMLResponse)
async def index():
    with open(os.path.join("static", "index.html"), "r", encoding="utf-8") as f:
        return f.read()


@app.post("/api/chat")
async def chat(request: Request):
    data = await request.json()
    messages = data.get("messages", [])
    reply = call_openai_with_tools(messages)
    return JSONResponse(reply)


@app.post("/api/refresh-project")
async def refresh_project():
    result = git_refresh()
    return JSONResponse({"message": result})


@app.post("/api/commit")
async def commit(request: Request):
    data = await request.json()
    message = data.get("message", "")
    result = git_commit_and_push(message)
    return JSONResponse({"message": result})
