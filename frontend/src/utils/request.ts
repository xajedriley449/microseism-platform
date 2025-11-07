import axios from 'axios'
import { API_BASE } from '../services/api'
const request = axios.create({ baseURL: API_BASE })
request.interceptors.response.use(r => r.data, e => Promise.reject(e))
export default request
