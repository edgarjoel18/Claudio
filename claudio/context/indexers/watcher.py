from __future__ import annotations

import platform
import threading
from pathlib import Path

from watchdog.observers import Observer
from watchdog.observers.polling import PollingObserver
from watchdog.events import FileSystemEventHandler, FileSystemEvent

from claudio.context.indexers.code_parser import ALL_EXTENSIONS
from claudio.observability.logging import get_logger

logger = get_logger(__name__)

# a watchdog Observer runs in a background daemon thread watching the
# project dir recursively. on change: OS fires event -> handler debounces
# it (editors fire several events per save) -> calls index_single_file() or
# remove_file_from_index() in semantic_chroma.py. keeps ChromaDB up to date
# so /ask reflects /plan or manual edits without a restart.

# editors fire several events per save (write + chmod + rename swap) - wait
# this long after the last one before acting, resetting on every new event
_DEBOUNCE_SECONDS = 1.5

def _get_observer() -> Observer:
   # macOS/Linux get native event-driven observers (FSEvents/inotify).
   # Windows falls back to polling - ReadDirectoryChangesW has edge cases
   # under heavy load and on network drives.
   if platform.system() == "Windows":
       return PollingObserver(timeout=2)
   return Observer()


class _CodebaseEventHandler(FileSystemEventHandler):
   # translates raw watchdog events into debounced indexer calls. only
   # reacts to extensions the indexer understands (ALL_EXTENSIONS);
   # directories and unrecognised extensions are ignored.
   #
   # each file gets its own threading.Timer - a new event for the same file
   # cancels the pending timer and starts a fresh one, so the indexer only
   # runs once the file has been stable for _DEBOUNCE_SECONDS.

   def __init__(self, on_change=None) -> None:
       # {filepath: timer} - timers are daemon threads so they don't block exit
       self._timers: dict[str, threading.Timer] = {}
       self._on_change = on_change

   def _is_indexable(self, path: str) -> bool:
       return Path(path).suffix.lower() in ALL_EXTENSIONS

   def _schedule(self, action: str, filepath: str) -> None:
       # action is "upsert" (create/modify) or "delete"
       existing = self._timers.pop(filepath, None)
       if existing:
           existing.cancel()

       timer = threading.Timer(_DEBOUNCE_SECONDS, self._run, args=(action, filepath))
       timer.daemon = True
       timer.start()
       self._timers[filepath] = timer

   def _run(self, action: str, filepath: str) -> None:
       # imported inside the method to avoid a circular import at module
       # load time (watcher <- semantic_chroma <- watcher)
       self._timers.pop(filepath, None)
       from claudio.context.indexers.semantic_chroma import (
           index_single_file,
           remove_file_from_index,
       )
       if action == "delete":
           remove_file_from_index(filepath)
       else:
           index_single_file(filepath)
       if self._on_change is not None:
           self._on_change()

   # watchdog event hooks

   def on_created(self, event: FileSystemEvent) -> None:
       if not event.is_directory and self._is_indexable(event.src_path):
           self._schedule("upsert", event.src_path)


   def on_modified(self, event: FileSystemEvent) -> None:
       if not event.is_directory and self._is_indexable(event.src_path):
           self._schedule("upsert", event.src_path)


   def on_deleted(self, event: FileSystemEvent) -> None:
       if not event.is_directory and self._is_indexable(event.src_path):
           self._schedule("delete", event.src_path)


   def on_moved(self, event: FileSystemEvent) -> None:
       # rename/move = delete the old path + upsert the new path. checked
       # independently since either path could be non-indexable.
       if not event.is_directory:
           if self._is_indexable(event.src_path):
               self._schedule("delete", event.src_path)
           if self._is_indexable(event.dest_path):
               self._schedule("upsert", event.dest_path)

def start_watcher(repo_path: str, on_change=None) -> Observer:
   # watches repo_path recursively in a daemon thread (won't block process
   # exit on Ctrl+C). on_change, if given, runs after every debounced index
   # update - used to invalidate the semantic cache when the codebase changes.
   handler  = _CodebaseEventHandler(on_change=on_change)
   observer = _get_observer()
   observer.schedule(handler, repo_path, recursive=True)
   observer.daemon = True
   observer.start()
   logger.info(f"Watchdog started on {repo_path} (backend: {type(observer).__name__})")
   return observer

def stop_watcher(observer: Observer) -> None:
   # called from the finally block of _run_async() in main.py so it
   # always runs regardless of how the REPL exits
   observer.stop()
   observer.join()
   logger.info("Watchdog stopped")