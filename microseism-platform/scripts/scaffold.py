import os
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def write_file(path: Path, content: str):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content.strip() + "\n", encoding="utf-8")

def main():
    # Root dirs
    ensure_dir(BASE / "backend/app")
    ensure_dir(BASE / "backend/tests")
    ensure_dir(BASE / "backend/alembic/versions")
    ensure_dir(BASE / "frontend/src")
    ensure_dir(BASE / "frontend/public")
    ensure_dir(BASE / "frontend/src/components/common")
    ensure_dir(BASE / "frontend/src/components/charts")
    ensure_dir(BASE / "frontend/src/components/forms")
    ensure_dir(BASE / "frontend/src/views")
    ensure_dir(BASE / "frontend/src/stores")
    ensure_dir(BASE / "frontend/src/services")
    ensure_dir(BASE / "frontend/src/utils")
    ensure_dir(BASE / "frontend/src/types")
    ensure_dir(BASE / "ml_service")
    ensure_dir(BASE / "docs")
    ensure_dir(BASE / "scripts")

    # Backend files
    write_file(BASE / "backend/requirements.txt", """
fastapi==0.115.0
uvicorn[standard]==0.30.0
SQLAlchemy==2.0.32
psycopg2-binary==2.9.9
alembic==1.13.2
pydantic==2.9.2
pydantic-settings==2.5.2
python-multipart==0.0.9
redis==5.0.8
celery==5.4.0
numpy==2.1.1
pandas==2.2.3
aiofiles==24.1.0
# Optional ML backends:
# torch==2.4.1
# tensorflow==2.17.0
""")

    write_file(BASE / "backend/Dockerfile", """
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt
COPY app /app/app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
""")

    # app structure
    write_file(BASE / "backend/app/__init__.py", """# package""")

    write_file(BASE / "backend/app/main.py", """
from fastapi import FastAPI
from app.api.v1.api import api_router
from app.core.config import settings

app = FastAPI(title="煤矿微震预测平台")
app.include_router(api_router, prefix="/api/v1")

@app.get("/health")
def health():
    return {"status": "ok", "version": "v1", "env": settings.ENV}
""")

    # core
    ensure_dir(BASE / "backend/app/core")
    write_file(BASE / "backend/app/core/__init__.py", """# core package""")
    write_file(BASE / "backend/app/core/config.py", """
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    ENV: str = "dev"
    DATABASE_URL: str = "postgresql+psycopg2://postgres:postgres@db:5432/microseism"
    REDIS_URL: str = "redis://redis:6379/0"
    SECRET_KEY: str = "change-me"
    CORS_ORIGINS: str = "*"

    class Config:
        env_file = ".env"

settings = Settings()
""")
    write_file(BASE / "backend/app/core/security.py", """
from datetime import timedelta, datetime
import secrets

def create_access_token(sub: str, expires_delta: timedelta | None = None) -> str:
    # 简化实现，实际可换JWT
    token = secrets.token_urlsafe(32)
    return token
""")
    write_file(BASE / "backend/app/core/database.py", """
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from app.core.config import settings

engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

class Base(DeclarativeBase):
    pass

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
""")

    # models
    ensure_dir(BASE / "backend/app/models")
    write_file(BASE / "backend/app/models/__init__.py", """# models""")
    write_file(BASE / "backend/app/models/microseism.py", """
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy import Integer, Float, String, DateTime
from app.core.database import Base
from datetime import datetime

class Microseism(Base):
    __tablename__ = "microseism"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True, default=datetime.utcnow)
    energy: Mapped[float] = mapped_column(Float)
    magnitude: Mapped[float] = mapped_column(Float)
    x: Mapped[float] = mapped_column(Float)
    y: Mapped[float] = mapped_column(Float)
    z: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(64), default="sensor")
""")
    write_file(BASE / "backend/app/models/prediction.py", """
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy import Integer, Float, DateTime
from app.core.database import Base
from datetime import datetime

class Prediction(Base):
    __tablename__ = "prediction"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    input_ref: Mapped[int] = mapped_column(Integer, index=True)
    risk_score: Mapped[float] = mapped_column(Float)
    magnitude_pred: Mapped[float] = mapped_column(Float)
""")
    write_file(BASE / "backend/app/models/user.py", """
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy import Integer, String, DateTime
from app.core.database import Base
from datetime import datetime

class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    hashed_password: Mapped[str] = mapped_column(String(256))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    role: Mapped[str] = mapped_column(String(32), default="user")
""")

    # schemas
    ensure_dir(BASE / "backend/app/schemas")
    write_file(BASE / "backend/app/schemas/__init__.py", """# schemas""")
    write_file(BASE / "backend/app/schemas/microseism.py", """
from pydantic import BaseModel
from datetime import datetime

class MicroseismBase(BaseModel):
    timestamp: datetime | None = None
    energy: float
    magnitude: float
    x: float
    y: float
    z: float
    source: str | None = None

class MicroseismCreate(MicroseismBase):
    pass

class MicroseismOut(MicroseismBase):
    id: int
    class Config:
        from_attributes = True
""")
    write_file(BASE / "backend/app/schemas/prediction.py", """
from pydantic import BaseModel
from datetime import datetime

class PredictionCreate(BaseModel):
    input_ids: list[int]

class PredictionOut(BaseModel):
    id: int
    created_at: datetime
    input_ref: int
    risk_score: float
    magnitude_pred: float
    class Config:
        from_attributes = True
""")

    # api
    ensure_dir(BASE / "backend/app/api")
    write_file(BASE / "backend/app/api/__init__.py", """# api""")
    ensure_dir(BASE / "backend/app/api/v1/endpoints")
    write_file(BASE / "backend/app/api/v1/__init__.py", """# v1""")
    write_file(BASE / "backend/app/api/v1/api.py", """
from fastapi import APIRouter
from .endpoints import data, predict, visualize, auth

api_router = APIRouter()
api_router.include_router(data.router, prefix="/data", tags=["data"])
api_router.include_router(predict.router, prefix="/predict", tags=["predict"])
api_router.include_router(visualize.router, prefix="/visualize", tags=["visualize"])
api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
""")
    write_file(BASE / "backend/app/api/v1/endpoints/__init__.py", """# endpoints""")
    write_file(BASE / "backend/app/api/v1/endpoints/data.py", """
from fastapi import APIRouter, Depends, UploadFile, File
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.schemas.microseism import MicroseismCreate, MicroseismOut
from app.services.data_service import DataService

router = APIRouter()

@router.post("/upload")
async def upload_data(file: UploadFile = File(...), db: Session = Depends(get_db)):
    # 简化：仅返回文件名
    return {"filename": file.filename}

@router.post("/", response_model=MicroseismOut)
def create_item(item: MicroseismCreate, db: Session = Depends(get_db)):
    return DataService(db).create(item)

@router.get("/", response_model=list[MicroseismOut])
def list_items(skip: int = 0, limit: int = 50, db: Session = Depends(get_db)):
    return DataService(db).list(skip=skip, limit=limit)
""")
    write_file(BASE / "backend/app/api/v1/endpoints/predict.py", """
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.schemas.prediction import PredictionCreate, PredictionOut
from app.services.prediction_service import PredictionService

router = APIRouter()

@router.post("/", response_model=list[PredictionOut])
def predict(payload: PredictionCreate, db: Session = Depends(get_db)):
    return PredictionService(db).predict_by_ids(payload.input_ids)
""")
    write_file(BASE / "backend/app/api/v1/endpoints/visualize.py", """
from fastapi import APIRouter

router = APIRouter()

@router.get("/timeseries")
def timeseries():
    # 返回简单示例数据
    return {"t": [1,2,3], "energy":[10,12,9]}
""")
    write_file(BASE / "backend/app/api/v1/endpoints/auth.py", """
from fastapi import APIRouter
from app.core.security import create_access_token

router = APIRouter()

@router.post("/login")
def login(username: str, password: str):
    # 简化：不校验，返回token
    return {"access_token": create_access_token(username), "token_type": "bearer"}
""")

    # services
    ensure_dir(BASE / "backend/app/services")
    write_file(BASE / "backend/app/services/__init__.py", """# services""")
    write_file(BASE / "backend/app/services/data_service.py", """
from sqlalchemy.orm import Session
from app.models.microseism import Microseism
from app.schemas.microseism import MicroseismCreate

class DataService:
    def __init__(self, db: Session):
        self.db = db

    def create(self, item: MicroseismCreate) -> Microseism:
        obj = Microseism(**item.model_dump())
        self.db.add(obj)
        self.db.commit()
        self.db.refresh(obj)
        return obj

    def list(self, skip=0, limit=50):
        return self.db.query(Microseism).offset(skip).limit(limit).all()
""")
    write_file(BASE / "backend/app/services/prediction_service.py", """
from sqlalchemy.orm import Session
from app.models.prediction import Prediction
from app.models.microseism import Microseism
from app.ml.predictor import Predictor
from datetime import datetime

class PredictionService:
    def __init__(self, db: Session):
        self.db = db
        self.predictor = Predictor()

    def predict_by_ids(self, ids: list[int]):
        results = []
        rows = self.db.query(Microseism).filter(Microseism.id.in_(ids)).all()
        for r in rows:
            out = self.predictor.predict_one({
                "energy": r.energy, "magnitude": r.magnitude, "x": r.x, "y": r.y, "z": r.z
            })
            pred = Prediction(
                created_at=datetime.utcnow(),
                input_ref=r.id,
                risk_score=out["risk_score"],
                magnitude_pred=out["magnitude_pred"]
            )
            self.db.add(pred)
            self.db.commit()
            self.db.refresh(pred)
            results.append(pred)
        return results
""")
    write_file(BASE / "backend/app/services/model_loader.py", """
class ModelLoader:
    def load(self):
        # 返回占位模型
        return {"name": "dummy-model", "version": "0.1.0"}
""")
    write_file(BASE / "backend/app/services/visualization_service.py", """
class VisualizationService:
    def timeseries(self):
        return {"t": [1,2,3], "v":[1,1,2]}
""")

    # utils
    ensure_dir(BASE / "backend/app/utils")
    write_file(BASE / "backend/app/utils/__init__.py", """# utils""")
    write_file(BASE / "backend/app/utils/data_processor.py", """
import pandas as pd

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    return df.fillna(0.0)
""")
    write_file(BASE / "backend/app/utils/file_utils.py", """
from pathlib import Path

def save_bytes(base: Path, filename: str, content: bytes) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    p = base / filename
    p.write_bytes(content)
    return p
""")
    write_file(BASE / "backend/app/utils/time_utils.py", """
from datetime import datetime

def parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s)
""")

    # ml
    ensure_dir(BASE / "backend/app/ml/models")
    write_file(BASE / "backend/app/ml/__init__.py", """# ml""")
    write_file(BASE / "backend/app/ml/predictor.py", """
class Predictor:
    def __init__(self):
        self.model = {"name": "dummy"}

    def predict_one(self, features: dict) -> dict:
        # 简单规则占位
        risk = float(features.get("energy", 0)) * 0.1 + float(features.get("magnitude", 0)) * 0.5
        return {"risk_score": round(risk, 3), "magnitude_pred": round(features.get("magnitude", 0) * 1.02, 3)}
""")
    write_file(BASE / "backend/app/ml/preprocessor.py", """
def transform(batch: list[dict]) -> list[list[float]]:
    return [[d.get("energy",0), d.get("magnitude",0), d.get("x",0), d.get("y",0), d.get("z",0)] for d in batch]
""")
    write_file(BASE / "backend/app/ml/models/microseism_model.h5", "placeholder")

    # tests
    write_file(BASE / "backend/tests/test_app.py", """
def test_placeholder():
    assert 1 == 1
""")

    # alembic
    write_file(BASE / "backend/alembic/env.py", """
# Alembic placeholder: configure metadata and DB URL before running migrations.
""")

    # Frontend files
    write_file(BASE / "frontend/package.json", r"""
{
  "name": "microseism-frontend",
  "version": "0.1.0",
  "private": true,
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "vite build && vue-tsc --noEmit",
    "preview": "vite preview"
  },
  "dependencies": {
    "axios": "^1.7.7",
    "echarts": "^5.5.1",
    "element-plus": "^2.7.8",
    "pinia": "^2.2.4",
    "three": "^0.169.0",
    "vue": "^3.5.10",
    "vue-router": "^4.4.5"
  },
  "devDependencies": {
    "@types/node": "^22.7.5",
    "@vitejs/plugin-vue": "^5.1.4",
    "typescript": "^5.6.2",
    "vite": "^5.4.8",
    "vue-tsc": "^2.1.6"
  }
}
""")
    write_file(BASE / "frontend/vite.config.ts", """
import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: { host: true, port: 5173 },
})
""")
    write_file(BASE / "frontend/tsconfig.json", """
{
  "compilerOptions": {
    "target": "ES2020",
    "useDefineForClassFields": true,
    "module": "ESNext",
    "moduleResolution": "Bundler",
    "strict": true,
    "jsx": "preserve",
    "resolveJsonModule": true,
    "isolatedModules": true,
    "esModuleInterop": true,
    "lib": ["ES2020", "DOM"],
    "skipLibCheck": true,
    "types": ["node"]
  },
  "include": ["src/**/*", "src/**/*.vue"]
}
""")
    write_file(BASE / "frontend/Dockerfile", """
FROM node:20-alpine AS build
WORKDIR /app
COPY package.json package-lock.json* /app/
RUN npm i --no-audit --no-fund
COPY . /app
RUN npm run build

FROM nginx:1.27-alpine
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
""")
    write_file(BASE / "frontend/public/index.html", """
<!doctype html>
<html lang="zh-cn">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>煤矿微震预测平台</title>
  </head>
  <body>
    <div id="app"></div>
    <script type="module" src="/src/main.ts"></script>
  </body>
</html>
""")
    write_file(BASE / "frontend/src/main.ts", """
import { createApp } from 'vue'
import { createPinia } from 'pinia'
import ElementPlus from 'element-plus'
import 'element-plus/dist/index.css'
import App from './App.vue'
import router from './router'

createApp(App).use(createPinia()).use(router).use(ElementPlus).mount('#app')
""")
    write_file(BASE / "frontend/src/App.vue", """
<template>
  <router-view />
</template>
<script setup lang="ts"></script>
<style>
html, body, #app { height: 100%; margin: 0; }
</style>
""")
    write_file(BASE / "frontend/src/router.ts", """
import { createRouter, createWebHistory } from 'vue-router'

const DataManagement = () => import('./views/DataManagement.vue')
const Prediction = () => import('./views/Prediction.vue')
const Visualization = () => import('./views/Visualization.vue')
const RealTimeMonitor = () => import('./views/RealTimeMonitor.vue')
const UserManagement = () => import('./views/UserManagement.vue')

export default createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', redirect: '/data' },
    { path: '/data', component: DataManagement },
    { path: '/predict', component: Prediction },
    { path: '/viz', component: Visualization },
    { path: '/realtime', component: RealTimeMonitor },
    { path: '/users', component: UserManagement }
  ]
})
""")

    # views
    write_file(BASE / "frontend/src/views/DataManagement.vue", """
<template>
  <div>
    <h2>数据管理</h2>
    <DataUpload @uploaded="refresh" />
    <BaseTable :rows="rows" />
  </div>
</template>
<script setup lang="ts">
import { ref, onMounted } from 'vue'
import DataUpload from '../components/forms/DataUpload.vue'
import BaseTable from '../components/common/BaseTable.vue'
import { listData } from '../services/dataApi'
const rows = ref<any[]>([])
const refresh = async () => { rows.value = await listData() }
onMounted(refresh)
</script>
""")
    write_file(BASE / "frontend/src/views/Prediction.vue", """
<template>
  <div>
    <h2>预测分析</h2>
    <PredictionForm @submit="onSubmit" />
  </div>
</template>
<script setup lang="ts">
import PredictionForm from '../components/forms/PredictionForm.vue'
import { createPredict } from '../services/predictionApi'
const onSubmit = async (ids: number[]) => {
  const res = await createPredict({ input_ids: ids })
  console.log('predict result', res)
}
</script>
""")
    write_file(BASE / "frontend/src/views/Visualization.vue", """
<template>
  <div class="visualization">
    <SpatialDistribution3D :data="pts" />
    <TimeSeriesChart :data="ts" />
  </div>
</template>
<script setup lang="ts">
import { ref, onMounted } from 'vue'
import SpatialDistribution3D from '../components/charts/SpatialDistribution3D.vue'
import TimeSeriesChart from '../components/charts/TimeSeriesChart.vue'
import { getTimeSeries } from '../services/dataApi'
const pts = ref<any[]>([])
const ts = ref<any>({ t: [], energy: [] })
onMounted(async () => { ts.value = await getTimeSeries() })
</script>
<style>
.visualization { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
</style>
""")
    write_file(BASE / "frontend/src/views/RealTimeMonitor.vue", """
<template><div><h2>实时监控</h2><p>即将上线</p></div></template>
<script setup lang="ts"></script>
""")
    write_file(BASE / "frontend/src/views/UserManagement.vue", """
<template><div><h2>用户管理</h2><p>即将上线</p></div></template>
<script setup lang="ts"></script>
""")

    # components
    write_file(BASE / "frontend/src/components/common/BaseTable.vue", """
<template>
  <table border="1" cellspacing="0" cellpadding="6">
    <thead><tr><th v-for="h in headers" :key="h">{{ h }}</th></tr></thead>
    <tbody>
      <tr v-for="(r, i) in rows" :key="i">
        <td v-for="(v, k) in r" :key="k">{{ v }}</td>
      </tr>
    </tbody>
  </table>
</template>
<script setup lang="ts">
defineProps<{ rows: any[] }>()
const headers = Object.keys((defineProps as any).rows?.[0] || { id: 'ID' })
</script>
""")
    write_file(BASE / "frontend/src/components/common/BaseChart.vue", """
<template><div>BaseChart Placeholder</div></template>
<script setup lang="ts"></script>
""")
    write_file(BASE / "frontend/src/components/common/BaseMap.vue", """
<template><div>BaseMap Placeholder</div></template>
<script setup lang="ts"></script>
""")
    write_file(BASE / "frontend/src/components/charts/TimeSeriesChart.vue", """
<template>
  <div>
    <h3>时间序列</h3>
    <pre>{{ data }}</pre>
  </div>
</template>
<script setup lang="ts">
defineProps<{ data: any }>()
</script>
""")
    write_file(BASE / "frontend/src/components/charts/EnergyDistributionChart.vue", """
<template><div>能量分布图占位</div></template>
<script setup lang="ts"></script>
""")
    write_file(BASE / "frontend/src/components/charts/SpatialDistribution3D.vue", """
<template><div>3D 空间分布占位（Three.js）</div></template>
<script setup lang="ts">
defineProps<{ data?: any[] }>()
</script>
""")
    write_file(BASE / "frontend/src/components/forms/DataUpload.vue", """
<template>
  <div>
    <input type="file" @change="onFile" />
    <button @click="upload" :disabled="!file">上传</button>
  </div>
</template>
<script setup lang="ts">
import { ref } from 'vue'
import { uploadData } from '../../services/dataApi'
const emit = defineEmits(['uploaded'])
const file = ref<File | null>(null)
const onFile = (e: any) => { file.value = e.target.files?.[0] || null }
const upload = async () => {
  if (!file.value) return
  await uploadData(file.value)
  emit('uploaded')
}
</script>
""")
    write_file(BASE / "frontend/src/components/forms/PredictionForm.vue", """
<template>
  <div>
    <input v-model="ids" placeholder="输入ID，以逗号分隔"/>
    <button @click="submit">提交预测</button>
  </div>
</template>
<script setup lang="ts">
import { ref } from 'vue'
const emit = defineEmits(['submit'])
const ids = ref('')
const submit = () => {
  const arr = ids.value.split(',').map(v => parseInt(v.trim())).filter(v => !isNaN(v))
  emit('submit', arr)
}
</script>
""")

    # services
    write_file(BASE / "frontend/src/services/api.ts", """
export const API_BASE = import.meta.env.VITE_API_BASE || '/api/v1'
""")
    write_file(BASE / "frontend/src/utils/request.ts", """
import axios from 'axios'
import { API_BASE } from '../services/api'
const request = axios.create({ baseURL: API_BASE })
request.interceptors.response.use(r => r.data, e => Promise.reject(e))
export default request
""")
    write_file(BASE / "frontend/src/services/dataApi.ts", """
import request from '../utils/request'

export async function uploadData(file: File) {
  const form = new FormData()
  form.append('file', file)
  return request.post('/data/upload', form, {
    headers: { 'Content-Type': 'multipart/form-data' }
  })
}

export async function listData() {
  return request.get('/data?skip=0&limit=50')
}

export async function getTimeSeries() {
  return request.get('/visualize/timeseries')
}
""")
    write_file(BASE / "frontend/src/services/predictionApi.ts", """
import request from '../utils/request'
export async function createPredict(payload: { input_ids: number[] }) {
  return request.post('/predict', payload)
}
""")
    write_file(BASE / "frontend/src/services/authApi.ts", """
import request from '../utils/request'
export async function login(username: string, password: string) {
  return request.post('/auth/login', null, { params: { username, password } })
}
""")

    # stores
    write_file(BASE / "frontend/src/stores/dataStore.ts", """
import { defineStore } from 'pinia'
export const useDataStore = defineStore('data', { state: () => ({ items: [] as any[] }) })
""")
    write_file(BASE / "frontend/src/stores/predictionStore.ts", """
import { defineStore } from 'pinia'
export const usePredictionStore = defineStore('prediction', { state: () => ({ results: [] as any[] }) })
""")
    write_file(BASE / "frontend/src/stores/userStore.ts", """
import { defineStore } from 'pinia'
export const useUserStore = defineStore('user', { state: () => ({ token: '' }) })
""")

    # utils/types
    write_file(BASE / "frontend/src/utils/date.ts", """
export function formatISO(d: Date) { return d.toISOString() }
""")
    write_file(BASE / "frontend/src/utils/threejs.ts", """
export function initThree(container: HTMLElement) { /* placeholder */ }
""")
    write_file(BASE / "frontend/src/types/microseism.ts", """
export interface Microseism {
  id: number; timestamp: string; energy: number; magnitude: number; x: number; y: number; z: number; source?: string
}
""")
    write_file(BASE / "frontend/src/types/api.ts", """
export type ApiResponse<T> = T
""")

    # Optional ML service
    write_file(BASE / "ml_service/requirements.txt", """
fastapi==0.115.0
uvicorn[standard]==0.30.0
pydantic==2.9.2
numpy==2.1.1
""")
    write_file(BASE / "ml_service/Dockerfile", """
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt
COPY . /app
EXPOSE 9000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "9000"]
""")
    write_file(BASE / "ml_service/model_loader.py", """
class Model:
    def predict(self, x): return [0.5 for _ in x]

def load_model():
    return Model()
""")
    write_file(BASE / "ml_service/app.py", """
from fastapi import FastAPI
from pydantic import BaseModel
from model_loader import load_model

app = FastAPI(title="ML Service")
model = load_model()

class PredictIn(BaseModel):
    batch: list[list[float]]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(payload: PredictIn):
    return {"y": model.predict(payload.batch)}
""")

    # docker-compose
    write_file(BASE / "docker-compose.yml", """
version: "3.9"
services:
  db:
    image: postgres:14
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: postgres
      POSTGRES_DB: microseism
    ports: ["5432:5432"]
    volumes:
      - db_data:/var/lib/postgresql/data
  redis:
    image: redis:7
    ports: ["6379:6379"]
  backend:
    build: ./backend
    environment:
      DATABASE_URL: postgresql+psycopg2://postgres:postgres@db:5432/microseism
      REDIS_URL: redis://redis:6379/0
    depends_on: [db, redis]
    ports: ["8000:8000"]
  frontend:
    build: ./frontend
    depends_on: [backend]
    ports: ["5173:80"]
volumes:
  db_data:
""")

    # Docs (Markdown) and README
    write_file(BASE / "docs/api.md", """
# API 文档（占位）
- GET /health
- GET /api/v1/visualize/timeseries
- POST /api/v1/data/upload
- POST /api/v1/predict
- POST /api/v1/auth/login
""")
    write_file(BASE / "docs/deployment.md", """
# 部署说明（占位）
- docker-compose up -d
- Backend: http://localhost:8000
- Frontend: http://localhost:5173
""")
    write_file(BASE / "docs/user_guide.md", """
# 用户指南（占位）
- 上传数据 -> 提交预测 -> 查看可视化
""")
    write_file(BASE / "README.md", """
# 煤矿微震预测平台（MVP）
- Backend: FastAPI + SQLAlchemy
- Frontend: Vue 3 + TS + Vite
- 可选独立 ML Service

快速开始：
1) python scripts/scaffold.py
2) docker-compose up -d
3) Backend: uvicorn app.main:app --reload --app-dir backend/app
4) Frontend: cd frontend && npm i && npm run dev
""")

    # Scripts
    write_file(BASE / "scripts/init_db.py", """
# 初始化数据库：创建所有表
from backend.app.core.database import Base, engine
from backend.app import models  # noqa

if __name__ == "__main__":
    Base.metadata.create_all(bind=engine)
    print("DB initialized")
""")
    write_file(BASE / "scripts/import_data.py", """
# 数据导入占位
if __name__ == "__main__":
    print("import data placeholder")
""")
    write_file(BASE / "scripts/backup.sh", """
#!/usr/bin/env bash
echo "backup placeholder"
""")

    print("Project scaffold generated under:", BASE)

if __name__ == "__main__":
    main()
