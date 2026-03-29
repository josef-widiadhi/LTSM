# backend/services/progress_manager.py
import asyncio
from typing import Dict, Set
from fastapi import WebSocket


class ProgressManager:
    def __init__(self):
        self.connections: Dict[int, Set[WebSocket]] = {}
        self._lock = asyncio.Lock()

    async def connect(self, project_id: int, websocket: WebSocket):
        await websocket.accept()
        async with self._lock:
            if project_id not in self.connections:
                self.connections[project_id] = set()
            self.connections[project_id].add(websocket)

    async def disconnect(self, project_id: int, websocket: WebSocket):
        async with self._lock:
            if project_id in self.connections:
                self.connections[project_id].discard(websocket)
                if not self.connections[project_id]:
                    del self.connections[project_id]

    async def broadcast(self, project_id: int, message: dict):
        async with self._lock:
            if project_id not in self.connections:
                return

            disconnected = set()
            for ws in self.connections[project_id]:
                try:
                    await ws.send_json(message)
                except:
                    disconnected.add(ws)

            # Clean up disconnected
            for ws in disconnected:
                self.connections[project_id].discard(ws)


progress_manager = ProgressManager()