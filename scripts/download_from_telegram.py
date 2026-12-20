"""Download Chest X-Ray images and their comment-thread diagnoses from a Telegram channel.

Designed for channels like https://t.me/radiographiethoraciquedrhouri where each post
contains the radiograph image and the diagnosis is discussed in the post comments.

Outputs:
    data/raw/images/msg_<id>.jpg     (downloaded X-ray images)
    data/raw/dataset.jsonl           (one JSON record per post with caption + all comments)
    data/raw/dataset.csv             (flat CSV table for easy inspection / labeling)

Usage examples:
    python scripts/download_from_telegram.py --limit 10 --inspect
    python scripts/download_from_telegram.py --limit 100
    python scripts/download_from_telegram.py
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from telethon import TelegramClient
from telethon.errors import FloodWaitError, MsgIdInvalidError
from telethon.tl.types import MessageMediaDocument, MessageMediaPhoto
from tqdm import tqdm

DEFAULT_CHANNEL = "radiographiethoraciquedrhouri"
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def is_image_message(msg) -> bool:
    if isinstance(msg.media, MessageMediaPhoto):
        return True
    if isinstance(msg.media, MessageMediaDocument) and msg.file:
        mime = (msg.file.mime_type or "").lower()
        name = (msg.file.name or "").lower()
        if mime.startswith("image/") or name.endswith(IMAGE_EXTS):
            return True
    return False


def get_image_ext(msg) -> str:
    if isinstance(msg.media, MessageMediaPhoto):
        return ".jpg"
    if msg.file and msg.file.ext:
        return msg.file.ext.lower()
    if msg.file and msg.file.name:
        ext = Path(msg.file.name).suffix.lower()
        if ext in IMAGE_EXTS:
            return ext
    return ".jpg"


def load_existing_ids(jsonl_path: Path) -> set[int]:
    ids: set[int] = set()
    if not jsonl_path.exists():
        return ids
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "msg_id" in rec:
                    ids.add(int(rec["msg_id"]))
            except json.JSONDecodeError:
                continue
    return ids


async def fetch_comments(client: TelegramClient, entity, msg_id: int, max_comments: int) -> list[dict[str, Any]]:
    """Fetch comments attached to a channel post (handles missing discussion threads cleanly)."""
    comments: list[dict[str, Any]] = []
    try:
        async for reply in client.iter_messages(entity, reply_to=msg_id, limit=max_comments, reverse=True):
            text = (reply.message or "").strip()
            if not text:
                continue
            sender = None
            is_author = False
            try:
                if reply.from_id is not None:
                    sender = str(getattr(reply.from_id, "user_id", None) or getattr(reply.from_id, "channel_id", ""))
                is_author = bool(getattr(reply, "post", False) or (getattr(reply.from_id, "channel_id", None) == entity.id))
            except Exception:
                pass
            comments.append({
                "comment_id": reply.id,
                "date": reply.date.isoformat() if reply.date else None,
                "sender_id": sender,
                "is_channel_author": is_author,
                "text": text,
            })
    except MsgIdInvalidError:
        # Post has no linked discussion message / comments enabled
        return []
    except FloodWaitError as e:
        print(f"\nRate limited by Telegram. Sleeping {e.seconds + 2}s...")
        await asyncio.sleep(e.seconds + 2)
        return await fetch_comments(client, entity, msg_id, max_comments)
    except Exception as e:
        print(f"\nWarning: could not fetch comments for post #{msg_id}: {e}")
        return []
    return comments


def write_csv_from_jsonl(jsonl_path: Path, csv_path: Path) -> None:
    rows: list[dict[str, Any]] = []
    if not jsonl_path.exists():
        return
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            comments = rec.get("comments", [])
            author_comments = [c["text"] for c in comments if c.get("is_channel_author")]
            all_comments_text = " | ".join(c["text"].replace("\n", " ") for c in comments)
            author_text = " | ".join(t.replace("\n", " ") for t in author_comments)
            rows.append({
                "msg_id": rec.get("msg_id"),
                "date": rec.get("date"),
                "grouped_id": rec.get("grouped_id"),
                "image_path": rec.get("image_path"),
                "caption": (rec.get("caption") or "").replace("\n", " "),
                "num_comments": len(comments),
                "author_diagnosis_text": author_text,
                "all_comments_text": all_comments_text,
            })

    fieldnames = [
        "msg_id",
        "date",
        "grouped_id",
        "image_path",
        "caption",
        "num_comments",
        "author_diagnosis_text",
        "all_comments_text",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


async def run_scraper(args: argparse.Namespace) -> None:
    load_dotenv()

    api_id = os.getenv("TELEGRAM_API_ID")
    api_hash = os.getenv("TELEGRAM_API_HASH")
    channel_name = args.channel or os.getenv("TELEGRAM_CHANNEL") or DEFAULT_CHANNEL
    session_name = os.getenv("TELEGRAM_SESSION", "radio_ai_session")

    if not api_id or not api_hash:
        raise SystemExit(
            "Missing TELEGRAM_API_ID or TELEGRAM_API_HASH.\n"
            "Create an app at https://my.telegram.org -> API development tools,\n"
            "and add them to your local .env file."
        )

    output_dir = Path(args.output)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "dataset.jsonl"
    csv_path = output_dir / "dataset.csv"

    existing_ids = set() if args.overwrite else load_existing_ids(jsonl_path)
    if existing_ids:
        print(f"Resuming: {len(existing_ids)} post(s) already recorded in {jsonl_path}")

    async with TelegramClient(session_name, int(api_id), api_hash) as client:
        entity = await client.get_entity(channel_name)
        print(f"Connected to: {getattr(entity, 'title', channel_name)}")

        # Collect candidate image posts first so we can show progress cleanly
        mode = "a" if (jsonl_path.exists() and not args.overwrite) else "w"
        saved_count = 0

        with open(jsonl_path, mode, encoding="utf-8") as jsonl_file:
            pbar = tqdm(desc="Scraping posts", unit="post")
            async for msg in client.iter_messages(entity, limit=args.limit):
                pbar.update(1)
                if not is_image_message(msg):
                    continue
                if msg.id in existing_ids:
                    continue

                ext = get_image_ext(msg)
                img_filename = f"msg_{msg.id}{ext}"
                img_path = images_dir / img_filename

                if not args.inspect:
                    while True:
                        try:
                            if not img_path.exists():
                                await client.download_media(msg, file=str(img_path))
                            break
                        except FloodWaitError as e:
                            print(f"\nRate limited. Sleeping {e.seconds + 2}s...")
                            await asyncio.sleep(e.seconds + 2)

                comments = await fetch_comments(client, entity, msg.id, max_comments=args.max_comments)
                if args.delay > 0:
                    await asyncio.sleep(args.delay)

                record = {
                    "msg_id": msg.id,
                    "date": msg.date.isoformat() if msg.date else None,
                    "grouped_id": str(msg.grouped_id) if msg.grouped_id else None,
                    "image_path": str(img_path.as_posix()) if not args.inspect else None,
                    "caption": (msg.message or "").strip(),
                    "num_comments": len(comments),
                    "comments": comments,
                }

                if args.inspect:
                    print(f"\n--- Post #{msg.id} ({record['date']}) ---")
                    if record["caption"]:
                        print(f"Caption: {record['caption']}")
                    print(f"Comments ({len(comments)}):")
                    for c in comments[:5]:
                        tag = "[AUTHOR] " if c["is_channel_author"] else ""
                        print(f"  - {tag}{c['text']}")
                    if len(comments) > 5:
                        print(f"  ... (+{len(comments) - 5} more)")
                else:
                    jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    jsonl_file.flush()
                    existing_ids.add(msg.id)
                    saved_count += 1
                    pbar.set_postfix(images=saved_count, comments=len(comments))

            pbar.close()

    if not args.inspect:
        write_csv_from_jsonl(jsonl_path, csv_path)
        print(f"\nSaved {saved_count} new image post(s).")
        print(f"Metadata JSONL: {jsonl_path}")
        print(f"Metadata CSV:   {csv_path}")
        print(f"Images folder:  {images_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scrape X-ray images and comment diagnoses from a Telegram channel.")
    parser.add_argument("--channel", type=str, default=None, help=f"Channel username or URL (default: {DEFAULT_CHANNEL}).")
    parser.add_argument("--output", type=str, default="data/raw", help="Output directory (default: data/raw).")
    parser.add_argument("--limit", type=int, default=None, help="Max posts to scan (default: all posts).")
    parser.add_argument("--max-comments", type=int, default=50, help="Max comments to fetch per post (default: 50).")
    parser.add_argument("--delay", type=float, default=0.3, help="Delay between posts in seconds to avoid rate limits.")
    parser.add_argument("--inspect", action="store_true", help="Print posts & comments without downloading images.")
    parser.add_argument("--overwrite", action="store_true", help="Re-scrape from scratch instead of resuming.")
    return parser


if __name__ == "__main__":
    asyncio.run(run_scraper(build_parser().parse_args()))
