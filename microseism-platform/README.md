# 煤矿微震预测平台（MVP）

## 🏗️ 技术栈
- **后端**: FastAPI + SQLAlchemy + PostgreSQL
- **前端**: Vue 3 + TypeScript + Vite + Element Plus
- **数据库**: PostgreSQL 14
- **缓存**: Redis 7
- **可选独立 ML Service**: FastAPI

---

## 🚀 快速开始

### 前置要求
- Python 3.11+
- Node.js 20+
- Docker & Docker Compose

### 1️⃣ 生成项目结构

```bash
# 在项目根目录执行
#python scripts/scaffold.py
```

### 2️⃣ 启动基础设施（数据库 + Redis）

```bash
# 在项目根目录 /e:/develop/microseism-platform/ 执行
docker-compose up -d db redis

# 验证容器状态
docker-compose ps
```

### 3️⃣ 初始化数据库

```bash
# 在项目根目录执行
python scripts/init_db.py
```

### 4️⃣ 启动后端服务

#### 方式一：开发模式（推荐）
```bash
# 终端 1 - 在 backend 目录
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

#### 方式二：从根目录启动
```bash
# 终端 1 - 在项目根目录
cd backend && pip install -r requirements.txt && cd ..
uvicorn app.main:app --reload --app-dir backend/app --host 0.0.0.0 --port 8000
```

**后端服务地址：**
- API 根路径：http://localhost:8000
- Swagger 文档：http://localhost:8000/docs
- 健康检查：http://localhost:8000/health

### 5️⃣ 启动前端服务

```bash
# 终端 2 - 在 frontend 目录
cd frontend
npm install
npm run dev
```

**前端服务地址：** http://localhost:5173

---

## 📂 目录结构说明

```
microseism-platform/
├── backend/               # 后端 FastAPI 服务
│   ├── app/              # 应用代码
│   │   ├── api/          # API 路由
│   │   ├── core/         # 核心配置
│   │   ├── models/       # 数据库模型
│   │   ├── schemas/      # Pydantic 模型
│   │   ├── services/     # 业务逻辑
│   │   ├── ml/           # ML 模型和预测器
│   │   └── utils/        # 工具函数
│   ├── tests/            # 测试
│   └── requirements.txt  # Python 依赖
│
├── frontend/             # 前端 Vue 3 应用
│   ├── src/
│   │   ├── components/   # 通用组件
│   │   ├── views/        # 页面组件
│   │   ├── services/     # API 服务
│   │   ├── stores/       # 状态管理
│   │   └── utils/        # 工具函数
│   └── package.json      # Node 依赖
│
├── ml_service/           # 可选独立 ML 服务
├── scripts/              # 工具脚本
├── docs/                 # 项目文档
└── docker-compose.yml    # 容器编排
```

---

## 🔧 开发命令

### Docker 相关
```bash
# 启动所有服务（含前后端容器）
docker-compose up -d

# 仅启动基础设施
docker-compose up -d db redis

# 停止所有服务
docker-compose down

# 查看日志
docker-compose logs -f backend
docker-compose logs -f frontend

# 重建容器
docker-compose up -d --build
```

### 后端开发
```bash
# 运行测试
cd backend && pytest

# 数据库迁移（使用 Alembic）
cd backend && alembic revision --autogenerate -m "描述"
cd backend && alembic upgrade head

# 重新初始化数据库
python scripts/init_db.py
```

### 前端开发
```bash
# 类型检查
cd frontend && npm run build

# 预览生产构建
cd frontend && npm run preview
```

---

## 📊 核心功能模块

### ✅ 已实现（MVP）
1. **数据管理**
   - 数据上传接口
   - 数据列表查询
   - 数据库 CRUD

2. **预测分析**
   - 批量预测接口
   - 预测结果存储
   - 简单规则预测器（占位）

3. **基础可视化**
   - 时间序列数据接口
   - 前端图表组件骨架

### 🚧 待开发
- ECharts 集成
- Three.js 3D 可视化
- 实时监控看板
- 用户权限管理
- 报表导出

---

## 🌐 API 端点

### 数据管理
- `POST /api/v1/data/upload` - 上传数据
- `POST /api/v1/data/` - 创建数据记录
- `GET /api/v1/data/` - 查询数据列表

### 预测分析
- `POST /api/v1/predict/` - 批量预测

### 可视化
- `GET /api/v1/visualize/timeseries` - 时间序列数据

### 认证
- `POST /api/v1/auth/login` - 用户登录

详细文档：http://localhost:8000/docs

---

## 🔐 环境变量配置

创建 `backend/.env` 文件（可选）：

```env
ENV=dev
DATABASE_URL=postgresql+psycopg2://postgres:postgres@localhost:5432/microseism
REDIS_URL=redis://localhost:6379/0
SECRET_KEY=your-secret-key-change-in-production
CORS_ORIGINS=http://localhost:5173
```

创建 `frontend/.env` 文件（可选）：

```env
VITE_API_BASE=http://localhost:8000/api/v1
```

---

## 🐛 常见问题

### 1. 数据库连接失败
```bash
# 检查容器状态
docker-compose ps

# 查看数据库日志
docker-compose logs db

# 重启数据库
docker-compose restart db
```

### 2. 前端无法连接后端
- 确认后端服务运行在 `http://localhost:8000`
- 检查 CORS 配置（后端 `core/config.py`）
- 查看浏览器控制台错误信息

### 3. 端口冲突
- 修改 `docker-compose.yml` 中的端口映射
- 后端：修改 uvicorn 启动命令的 `--port`
- 前端：修改 `vite.config.ts` 中的 `server.port`

---

## 📖 开发路线图

### 第一阶段：核心基础（已完成 ✅）
- [x] 项目架构搭建
- [x] 数据库设计
- [x] 基础 API 开发
- [x] 前端路由和页面骨架

### 第二阶段：数据管理（进行中 🚧）
- [ ] 完善数据上传逻辑
- [ ] 数据预处理功能
- [ ] 数据查询和筛选

### 第三阶段：核心预测（待开发 📋）
- [ ] 集成真实 ML 模型
- [ ] 批量预测优化
- [ ] 预测结果对比

### 第四阶段：可视化（待开发 📋）
- [ ] ECharts 2D 图表
- [ ] Three.js 3D 空间展示
- [ ] 实时数据看板

### 第五阶段：高级功能（待开发 📋）
- [ ] 用户认证和权限
- [ ] 自动预警系统
- [ ] 报表导出

---

## 👥 贡献指南

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

---

## 📄 许可证

MIT License

---

## 📧 联系方式

项目维护者：[你的名字]
邮箱：[你的邮箱]
