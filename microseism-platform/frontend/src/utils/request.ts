import axios, { 
  AxiosInstance, 
  InternalAxiosRequestConfig, 
  AxiosResponse,
  AxiosError 
} from 'axios'
import { ElMessage, ElNotification } from 'element-plus'
import { API_BASE } from '../services/api'

console.log('🔧 Axios Base URL:', API_BASE)

// 错误响应接口
interface ErrorResponse {
  detail?: string
  message?: string
  errors?: Record<string, string[]>  // 字段验证错误
  status_code?: number
}

const request: AxiosInstance = axios.create({ 
  baseURL: API_BASE,
  timeout: 10000,
  headers: {
    'Content-Type': 'application/json'
  }
})

// 请求拦截器
request.interceptors.request.use(
  (config: InternalAxiosRequestConfig): InternalAxiosRequestConfig => {
    console.log('📤 请求:', config.method?.toUpperCase(), config.url)
    return config
  },
  (error: AxiosError): Promise<never> => {
    console.error('❌ 请求错误:', error)
    return Promise.reject(error)
  }
)

// 响应拦截器
request.interceptors.response.use(
  <T = any>(response: AxiosResponse<T>): T => {
    console.log('📥 响应:', response.status, response.config.url)
    return response.data
  },
  (error: AxiosError<ErrorResponse>): Promise<never> => {
    console.error('❌ 错误:', error.response?.status, error.config?.url)
    
    // 处理不同的错误状态码
    const status = error.response?.status
    const data = error.response?.data
    
    switch (status) {
      case 400:
        // 请求参数错误
        if (data?.errors) {
          // 显示字段验证错误
          const errorMessages = Object.entries(data.errors)
            .map(([field, messages]) => `${field}: ${messages.join(', ')}`)
            .join('\n')
          ElNotification({
            title: '参数验证失败',
            message: errorMessages,
            type: 'error',
            duration: 5000
          })
        } else {
          ElMessage.error(data?.detail || '请求参数错误')
        }
        break
        
      case 401:
        ElMessage.error('未授权，请先登录')
        // router.push('/login')
        break
        
      case 403:
        ElMessage.error('权限不足')
        break
        
      case 404:
        ElMessage.error(`资源不存在：${error.config?.url}`)
        break
        
      case 422:
        // FastAPI 验证错误
        ElMessage.error(data?.detail || '数据验证失败')
        break
        
      case 500:
        ElMessage.error('服务器内部错误，请稍后重试')
        break
        
      case 502:
      case 503:
      case 504:
        ElMessage.error('服务暂时不可用，请稍后重试')
        break
        
      default:
        const message = data?.detail 
          || data?.message 
          || error.message 
          || '请求失败'
        ElMessage.error(message)
    }
    
    return Promise.reject(error)
  }
)

export default request