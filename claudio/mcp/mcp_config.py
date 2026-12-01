import os
import re
import json
from pathlib import Path
from dotenv import load_dotenv


load_dotenv()


_CONFIG_PATH = Path(__file__).parent / "mcp_servers.json"


def load_mcp_configs() -> dict:
 # CWD is injected at load time so ${CWD} in the config resolves to the
 # directory claudio was launched from, not the package install location
 os.environ.setdefault("CWD", str(Path.cwd()))
 raw = json.loads(_CONFIG_PATH.read_text())
 # replace ${VAR} placeholders with actual env var values
 resolved = re.sub(r"\$\{(\w+)\}", lambda m: os.getenv(m.group(1), ""), json.dumps(raw))
 return json.loads(resolved).get("mcp_servers", {})
