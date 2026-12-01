import os
import chromadb

from claudio.config import config
from claudio.context.indexers.code_parser import parse_file, get_source_files
from claudio.llm.factory import get_embedder
from claudio.observability.logging import get_logger

logger = get_logger(__name__)

# incremental indexing: every chunk stores an "mtime" (the file's
# last-modified time when indexed). index_codebase() reads current mtimes
# from disk, compares against stored mtimes, and only re-embeds files whose
# mtime changed - unchanged files are skipped, deleted files are removed.
# doc_id = "{filepath}::{chunk_name}::{start_line}" so every chunk is
# uniquely addressable for upsert/delete.

def _get_collection() -> chromadb.Collection:
   chroma_client = chromadb.PersistentClient(path=config["chromadb"]["persist_dir"])
   return chroma_client.get_or_create_collection(name=config["chromadb"]["collection_name"])

def _get_indexed_mtimes(collection: chromadb.Collection) -> dict[str, float]:
   # a file has many chunks - take the highest mtime seen across them
   # (should all match, but max() is safe if they ever drift)
   results = collection.get(include=["metadatas"])
   mtimes: dict[str, float] = {}
   for meta in results["metadatas"]:
       source = meta.get("source", "")
       mtime  = meta.get("mtime", 0.0)
       if source and mtime > mtimes.get(source, 0.0):
           mtimes[source] = mtime
   return mtimes

def _delete_file_chunks(collection: chromadb.Collection, filepath: str) -> None:
   # called before re-embedding a changed file so old chunks (e.g. from a
   # renamed function) don't accumulate alongside the new ones
   results = collection.get(where={"source": filepath}, include=[])
   if results["ids"]:
       collection.delete(ids=results["ids"])
       logger.debug(f"Deleted {len(results['ids'])} chunks for {filepath}")

def _embed_file(collection: chromadb.Collection, filepath: str, mtime: float) -> int:
   # shared by index_codebase() and index_single_file() - returns the number
   # of chunks indexed (0 on parse error)
   embedder = get_embedder()
   try:
       chunks = parse_file(filepath)
   except (SyntaxError, ValueError) as e:
       logger.error(f"Skipping {filepath}: {e}")
       return 0

   for chunk in chunks:
       # doc_id is stable across re-runs for the same chunk - upsert is safe
       doc_id = f"{chunk.source}::{chunk.name}::{chunk.start_line}"
       collection.upsert(
           ids=[doc_id],
           embeddings=[embedder.embed_query(chunk.content)],
           documents=[chunk.content],
           metadatas=[{
               "source":     chunk.source,
               "name":       chunk.name,
               "type":       chunk.type,
               "start_line": chunk.start_line,
               "end_line":   chunk.end_line,
               "mtime":      mtime,
           }]
       )
   return len(chunks)

# used by watcher.py (per-file, real-time)

def index_single_file(filepath: str) -> None:
   # called by the watchdog handler on create/modify - always deletes
   # existing chunks first so stale ones (e.g. a renamed function) don't
   # linger alongside the new ones
   if not os.path.exists(filepath):
       return  # may have been deleted between the event firing and this call
   collection = _get_collection()
   mtime      = os.path.getmtime(filepath)
   _delete_file_chunks(collection, filepath)
   n = _embed_file(collection, filepath, mtime)
   logger.info(f"Watchdog indexed {filepath} → {n} chunks")

def remove_file_from_index(filepath: str) -> None:
   # called by the watchdog handler on delete
   collection = _get_collection()
   _delete_file_chunks(collection, filepath)
   logger.info(f"Watchdog removed {filepath} from index")

# used by main.py (full scan, startup + /reindex + post-/plan)

def index_codebase(repo_path: str) -> chromadb.Collection:
   # new files get embedded, changed files get re-embedded, deleted files
   # get their chunks removed, unchanged files are skipped (mtime matches).
   # safe to call repeatedly - fast after the first run.
   collection     = _get_collection()
   current_files  = {f: os.path.getmtime(f) for f in get_source_files(repo_path)}
   indexed_mtimes = _get_indexed_mtimes(collection)

   # remove chunks for files no longer on disk
   deleted = set(indexed_mtimes) - set(current_files)
   for filepath in deleted:
       logger.info(f"Removing deleted file from index: {filepath}")
       _delete_file_chunks(collection, filepath)

   # index new or changed files, skip unchanged
   added = changed = skipped = 0
   for filepath, mtime in current_files.items():
       if indexed_mtimes.get(filepath) == mtime:
           skipped += 1
           continue

       if filepath in indexed_mtimes:
           _delete_file_chunks(collection, filepath)  # mtime changed, drop old chunks first
           changed += 1
       else:
           added += 1

       _embed_file(collection, filepath, mtime)

   logger.info(
       f"Index updated — added: {added}, changed: {changed}, "
       f"deleted: {len(deleted)}, skipped: {skipped} | total: {collection.count()}"
   )
   return collection

def show_index(collection: chromadb.Collection) -> None:
   from rich.console import Console
   console = Console()
   results = collection.get(include=["documents", "metadatas", "embeddings"])
   console.print(f"\n[bold]Semantic Index — {collection.count()} chunks[/bold]\n")

   for i, (doc, meta, emb) in enumerate(zip(
       results["documents"],
       results["metadatas"],
       results["embeddings"]
   )):
       console.print(f"[bold cyan]── Chunk {i+1} ──────────────────────────[/bold cyan]")
       console.print(f"  File     : {meta['source']}")
       console.print(f"  Name     : {meta['name']} ({meta['type']})")
       console.print(f"  Lines    : {meta['start_line']} - {meta['end_line']}")
       console.print(f"  Embedding: [{', '.join(f'{v:.4f}' for v in emb[:5])}...] ({len(emb)} dims)")
       console.print(f"  Code     :\n[dim]{doc[:300]}[/dim]\n")
