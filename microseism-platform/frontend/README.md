这是一个基于 Vue 3 + TypeScript + Vite 构建的现代前端单页应用（SPA）。整体架构清晰，采用了目前 Vue 生态中最主流的技术栈（Vue Router 进行路由管理，Pinia 进行状态管理，Element Plus 作为 UI 组件库，ECharts 和 Three.js 用于数据可视化）。

下面我为您详细梳理 `frontend` 目录下各个文件和文件夹的作用：

### 1. 根目录及配置层
*   **`.env`**: 环境变量配置文件。定义了前端应用请求后端的 API 基础地址（如 `VITE_API_BASE=http://localhost:8000/api/v1`），使得前端在开发和生产环境下可以灵活切换后台接口。
*   **`Dockerfile`**: Docker 镜像构建配置。采用了两阶段构建：先使用 Node.js 镜像编译打包（`npm run build`），然后将打包好的静态文件放入 Nginx 镜像中进行轻量级部署。
*   **`index.html`**: 项目的入口 HTML 文件。应用加载时，浏览器首先读取此文件，其中 `<div id="app"></div>` 是 Vue 实例挂载的根节点，随后通过 `<script type="module" src="/src/main.ts"></script>` 加载整个 Vue 应用。
*   **`package.json` & `package-lock.json`**: Node.js 项目配置文件。记录了项目的依赖（如 `vue`, `axios`, `echarts`, `three` 等）、脚本命令（如 `dev`, `build`）以及版本锁定信息。
*   **`tsconfig.json`**: TypeScript 编译器配置文件。定义了 TS 的编译规则、路径别名（如 `@/*` 指向 `src/*`）以及目标 ECMAScript 版本等。
*   **`vite.config.ts`**: Vite 构建工具的配置文件。负责配置 Vue 插件引入、别名解析（`@` 指向 `src`）、依赖预构建优化（`optimizeDeps`）以及打包分块策略（如把 `three` 单独拆分出一个 chunk 优化加载速度）。

### 2. `public/`
存放不需要经过 Vite 编译（如 Webpack/Vite 里的 Loader 处理）的静态资源，比如 `favicon.ico` 或一些全局的配置文件。打包时该目录下的文件会被直接复制到输出目录的根目录下。

### 3. `src/` 核心业务代码层

#### 3.1 应用入口与全局配置
*   **`main.ts`**: Vue 应用的绝对入口。负责创建 Vue 应用实例，并挂载 Vue Router（路由）、Pinia（状态管理）以及 Element Plus 等全局插件，最后将其挂载到 `#app` 节点上。
*   **`App.vue`**: 根组件，所有页面的最外层容器。通常在这里放置全局的导航栏（Navbar）、侧边栏（Sidebar）以及 `<router-view>`（用于渲染匹配到的路由组件）。
*   **`router.ts`**: 路由配置文件。定义了 URL 路径与具体视图组件（Views）的映射关系。例如访问 `/prediction` 时会渲染 `Prediction.vue` 页面。
*   **`env.d.ts`**: TypeScript 声明文件，主要让 TS 能够识别 `.vue` 结尾的文件作为模块导入。

#### 3.2 视图层（Views）
`views/` 目录下存放的是页面级组件，对应导航栏的各个功能模块：
*   `Home.vue`: 首页/控制台（Dashboard），可能展示平台概览数据。
*   `CADManagement.vue`: CAD 图纸管理页面。
*   `DataManagement.vue`: 微震数据上传与管理页面。
*   `Prediction.vue`: 微震活动预测的核心页面（可能包含参数选择和触发预测的 UI）。
*   `Visualization.vue` & `RealTimeMonitor.vue`: 结果可视化和实时监测页面（会用到 ECharts 或 Three.js）。
*   `UserManagement.vue`: 用户权限和账号管理页面。

#### 3.3 组件层（Components）
`components/` 目录下存放可复用的 UI 组件（积木）：
*   `CADViewer.vue`: 一个用于在网页上渲染和交互 CAD 图纸的封装组件。
*   `charts/`: 存放封装好的各种 ECharts 图表组件（如折线图、云图等）。
*   `forms/`: 存放封装好的表单组件（如数据上传表单 `DataUpload.vue`）。
*   `prediction/`: 专门为“预测”业务模块封装的局部组件（例如图像帧播放器等）。

#### 3.4 状态管理（Stores）
`stores/` 目录使用 Pinia 管理跨组件的全局状态数据：
*   `dataStore.ts`: 管理系统中的原始数据集、选中状态等。
*   `predictionStore.ts`: 管理预测任务的参数、状态（加载中/完成）以及结果数据，供多个组件响应式使用。
*   `userStore.ts`: 管理当前登录用户的信息、Token 及权限状态。

#### 3.5 网络请求与接口（Services & Utils）
*   **`utils/request.ts`**: 基于 `axios` 封装的请求工具。通常在这里配置基础 URL、请求拦截器（如自动带上 JWT Token）和响应拦截器（如统一处理 401/500 等错误）。
*   **`services/`**: API 请求的集中管理处。将后端的接口按模块封装成前端的方法，方便组件直接调用，不用到处写 URL。
    *   `api.ts`: 基础 API 配置或公共接口。
    *   `cadApi.ts`, `dataApi.ts`, `predictionApi.ts`, `visualizeApi.ts`: 分别对应不同业务模块的后端交互接口。

#### 3.6 类型定义与通用工具（Types & Utils）
*   **`types/`**: 存放 TypeScript 接口定义（Interfaces/Types）。
    *   `api.ts`: 定义前后端交互请求/响应的通用数据结构。
    *   `microseism.ts`: 定义微震相关业务实体的结构（如监测点坐标、震级等）。
    *   `three.d.ts`: 补充 Three.js 的类型声明。
*   **`utils/`**: 存放纯函数工具类。
    *   `date.ts`: 时间格式化工具。
    *   `threejs.ts`: 封装的 Three.js 核心初始化、辅助方法等。

### 总结
前端架构是标准的“单向数据流”与“分层设计”。
当用户在 **`Prediction.vue` (视图层)** 操作时 -> 触发 **`predictionApi.ts` (服务层)** 发送网络请求到后端 -> 获取数据后存入 **`predictionStore.ts` (状态层)** -> **`components/` (组件层)** 监听到状态变化，利用 Three.js 或 ECharts 更新画面。