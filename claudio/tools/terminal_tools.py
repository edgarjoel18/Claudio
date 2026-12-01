import subprocess
import os
from langchain.tools import tool

# a denylist, not a sandbox - blocks the obviously destructive patterns,
# not a guarantee against every harmful command
_BLOCKED_COMMANDS = {"rm -rf /", "mkfs", "dd if=", ":(){:|:&};:"}
_TIMEOUT_SECONDS = 30

def _is_blocked(command: str) -> bool:
   return any(blocked_pattern in command for blocked_pattern in _BLOCKED_COMMANDS)

def _format_result(completed_process: subprocess.CompletedProcess) -> str:
   output_parts = []
   if completed_process.stdout:
       output_parts.append(completed_process.stdout.rstrip())
   if completed_process.stderr:
       output_parts.append(f"STDERR: {completed_process.stderr.rstrip()}")
   if completed_process.returncode != 0:
       output_parts.append(f"Exit code: {completed_process.returncode}")
   return "\n".join(output_parts) if output_parts else "(no output)"


@tool
def run_command(command: str) -> str:
   """Run a shell command and return its output. Times out after 30 seconds."""
   if not command or not command.strip():
       return "Error: command cannot be empty"
   if _is_blocked(command):
       return "Error: command is not allowed for safety reasons"
   try:
       completed_process = subprocess.run(
           command,
           shell=True,
           capture_output=True,
           text=True,
           timeout=_TIMEOUT_SECONDS,
       )
       return _format_result(completed_process)
   except subprocess.TimeoutExpired:
       return f"Error: command timed out after {_TIMEOUT_SECONDS} seconds"
   except Exception as e:
       return f"Error: {e}"


@tool
def run_in_directory(command: str, directory: str) -> str:
   """Run a shell command inside a specific directory. Times out after 30 seconds."""
   if not command or not command.strip():
       return "Error: command cannot be empty"
   if not directory or not directory.strip():
       return "Error: directory cannot be empty"
   if not os.path.exists(directory):
       return f"Error: directory does not exist: {directory}"
   if not os.path.isdir(directory):
       return f"Error: path is not a directory: {directory}"
   if _is_blocked(command):
       return "Error: command is not allowed for safety reasons"
   try:
       completed_process = subprocess.run(
           command,
           shell=True,
           capture_output=True,
           text=True,
           cwd=directory,
           timeout=_TIMEOUT_SECONDS,
       )
       return _format_result(completed_process)
   except subprocess.TimeoutExpired:
       return f"Error: command timed out after {_TIMEOUT_SECONDS} seconds"
   except Exception as e:
       return f"Error: {e}"
