from __future__ import annotations

from rich.console import Console

from claudio.tasks.task_store import SQLiteTaskStore
from claudio.observability.logging import get_logger

logger = get_logger(__name__)
console = Console()

class RecoveryManager:
   # resets tasks left IN_PROGRESS when the process crashed - single-process
   # serial execution means any IN_PROGRESS task at startup is unconditionally
   # orphaned (the process running it is gone), so no heartbeat check needed

   def __init__(self, store: SQLiteTaskStore) -> None:
       self.store = store

   def recover(self, project_id: str) -> int:
       # resets every IN_PROGRESS task for this project: retries left ->
       # PENDING, no retries left -> FAILED. returns tasks processed.
       with self.store._conn() as conn:
           crashed = conn.execute(
               """SELECT id, title, retry_count, max_retries
                  FROM tasks
                  WHERE project_id = ? AND status = 'in_progress'""",
               (project_id,)
           ).fetchall()

           for task in crashed:
               if task["retry_count"] < task["max_retries"]:
                   conn.execute(
                       """UPDATE tasks
                          SET status      = 'pending',
                              started_at  = NULL,
                              retry_count = retry_count + 1,
                              error       = 'CRASH: process died mid-execution'
                          WHERE id = ?""",
                       (task["id"],)
                   )
                   console.print(
                       f"[yellow]🔄 Recovered:[/yellow] {task['id']} ({task['title']}) "
                       f"→ PENDING (retry {task['retry_count'] + 1}/{task['max_retries']})"
                   )
               else:
                   conn.execute(
                       """UPDATE tasks
                          SET status = 'failed',
                              error  = 'CRASH: max retries exceeded after repeated crashes'
                          WHERE id = ?""",
                       (task["id"],)
                   )
                   console.print(f"[red]❌ Max retries exhausted:[/red] {task['id']} → FAILED")


       count = len(crashed)
       if count:
           console.print(f"[dim]Recovery complete: {count} task(s) processed.[/dim]\n")
       return count
