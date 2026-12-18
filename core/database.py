"""MongoDB access layer (motor). Users, jobs and per-day usage counters."""

from __future__ import annotations

import datetime as dt
import logging
from typing import Any, AsyncIterator, Optional

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import ASCENDING, DESCENDING, ReturnDocument
from pymongo.errors import DuplicateKeyError, PyMongoError

from core.info import settings

log = logging.getLogger(__name__)

JOB_STATUSES = ("pending", "queued", "processing", "done", "failed")
TERMINAL_STATUSES = ("done", "failed")


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def today_key() -> str:
    return utcnow().strftime("%Y-%m-%d")


class Database:
    """Thin async wrapper around the collections we use."""

    def __init__(self) -> None:
        self._client: Optional[AsyncIOMotorClient] = None
        self._db: Optional[AsyncIOMotorDatabase] = None

    async def connect(self) -> None:
        if self._client is not None:
            return
        self._client = AsyncIOMotorClient(
            settings.MONGO_URI,
            serverSelectionTimeoutMS=10_000,
            connectTimeoutMS=10_000,
            tz_aware=True,
        )
        self._db = self._client[settings.DB_NAME]
        try:
            await self._client.admin.command("ping")
            await self.users.create_index([("banned", ASCENDING)])
            await self.jobs.create_index([("created_at", DESCENDING)])
            await self.jobs.create_index([("status", ASCENDING)])
            await self.usage.create_index([("user_key", ASCENDING), ("date", ASCENDING)])
        except PyMongoError:
            log.exception("MongoDB initialisation failed")
            raise
        log.info("Connected to MongoDB database %r", settings.DB_NAME)

    async def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
            self._db = None
            log.info("MongoDB connection closed")

    def _require(self) -> AsyncIOMotorDatabase:
        if self._db is None:
            raise RuntimeError("Database is not connected")
        return self._db

    @property
    def users(self):
        return self._require()["users"]

    @property
    def jobs(self):
        return self._require()["jobs"]

    @property
    def usage(self):
        return self._require()["usage"]

    # ----------------------------------------------------------------- users
    async def touch_user(
        self,
        user_id: int,
        first_name: Optional[str] = None,
        username: Optional[str] = None,
        source: str = "bot",
    ) -> None:
        now = utcnow()
        set_fields: dict[str, Any] = {"last_seen": now}
        if first_name:
            set_fields["first_name"] = first_name
        if username:
            set_fields["username"] = username
        try:
            await self.users.update_one(
                {"_id": int(user_id)},
                {
                    "$set": set_fields,
                    "$setOnInsert": {"created_at": now, "banned": False, "source": source},
                },
                upsert=True,
            )
        except PyMongoError:
            log.exception("touch_user failed for %s", user_id)

    async def is_banned(self, user_id: int) -> bool:
        try:
            doc = await self.users.find_one({"_id": int(user_id)}, {"banned": 1})
        except PyMongoError:
            log.exception("is_banned failed for %s", user_id)
            return False
        return bool(doc and doc.get("banned"))

    async def set_ban(self, user_id: int, banned: bool) -> None:
        now = utcnow()
        await self.users.update_one(
            {"_id": int(user_id)},
            {
                "$set": {"banned": banned, "banned_at": now if banned else None},
                "$setOnInsert": {"created_at": now, "source": "admin"},
            },
            upsert=True,
        )

    async def count_users(self) -> int:
        return await self.users.count_documents({})

    async def iter_user_ids(self) -> AsyncIterator[int]:
        async for doc in self.users.find({}, {"_id": 1}).batch_size(500):
            yield int(doc["_id"])

    # ----------------------------------------------------------------- quota
    async def get_usage(self, user_key: str) -> int:
        try:
            doc = await self.usage.find_one({"_id": f"{user_key}:{today_key()}"})
        except PyMongoError:
            log.exception("get_usage failed for %s", user_key)
            return 0
        return int(doc.get("count", 0)) if doc else 0

    async def consume_quota(self, user_key: str, limit: int) -> tuple[bool, int]:
        """Atomically reserve one unit of quota.

        Returns (allowed, used_after). Never allows more than ``limit`` per day.
        """
        if limit <= 0:
            return False, 0
        date = today_key()
        doc_id = f"{user_key}:{date}"
        try:
            doc = await self.usage.find_one_and_update(
                {"_id": doc_id, "count": {"$lt": limit}},
                {
                    "$inc": {"count": 1},
                    "$setOnInsert": {"user_key": user_key, "date": date, "created_at": utcnow()},
                },
                upsert=True,
                return_document=ReturnDocument.AFTER,
            )
        except DuplicateKeyError:
            doc = None
        if doc is None:
            return False, await self.get_usage(user_key)
        return True, int(doc["count"])

    # ------------------------------------------------------------------ jobs
    async def create_job(self, doc: dict[str, Any]) -> dict[str, Any]:
        now = utcnow()
        doc.setdefault("created_at", now)
        doc.setdefault("updated_at", now)
        doc.setdefault("status", "pending")
        await self.jobs.insert_one(doc)
        return doc

    async def update_job(self, job_id: str, **fields: Any) -> None:
        fields["updated_at"] = utcnow()
        try:
            await self.jobs.update_one({"_id": job_id}, {"$set": fields})
        except PyMongoError:
            log.exception("update_job failed for %s", job_id)

    async def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        try:
            return await self.jobs.find_one({"_id": job_id})
        except PyMongoError:
            log.exception("get_job failed for %s", job_id)
            return None

    async def count_jobs(self, status: Optional[str] = None) -> int:
        query = {"status": status} if status else {}
        return await self.jobs.count_documents(query)

    async def jobs_today(self) -> int:
        start = utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        return await self.jobs.count_documents({"created_at": {"$gte": start}})


db = Database()
