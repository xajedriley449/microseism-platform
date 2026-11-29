import axios from 'axios'

const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1'

export interface ImageFrameInfo {
  filename: string
  date: string
  frame_type: 'original' | 'predicted'
  index: number
  url: string
}

export interface PredictionFramesResponse {
  original_frames: ImageFrameInfo[]
  predicted_frames: ImageFrameInfo[]
  combined_frames: ImageFrameInfo[]
  boundary_index: number
}

// 旧接口
export interface TimeRangeRequest {
  start_date?: string
  end_date?: string
  view_type?: string
}

// ✅ 新增：Txyz 请求，增加 vis_type 强制要求
export interface TxyzRequest {
  fusion_mode: string
  view_type: string
  data_type: string
  vis_type: string  // <--- 增加这行
}

export interface TxyzRequest {
  fusion_mode: string
  view_type: string
  data_type: string
  vis_type: string // <--- 加回来
}

export interface PredictionRequest {
  model_type?: string
}

export const getPredictionFrames = async (params?: TimeRangeRequest): Promise<PredictionFramesResponse> => {
  const response = await axios.get(`${API_BASE}/prediction/frames`, { params })
  return response.data
}

// ✅ 获取 txyz 图像序列（请求的是后端的 raw_interp 灰度图）
export const getTxyzPredictionFrames = async (params: TxyzRequest): Promise<PredictionFramesResponse> => {
  const response = await axios.get(`${API_BASE}/prediction/txyz/frames`, { params })
  return response.data
}

export const getImageUrl = (frameType: string, filename: string): string => {
  return `${API_BASE}/prediction/image/${frameType}/${filename}`
}

export const triggerPrediction = async (request: PredictionRequest = {}): Promise<any> => {
  const response = await axios.post(`${API_BASE}/prediction/trigger`, request)
  return response.data
}

export const getOriginalFrames = async (params?: TimeRangeRequest): Promise<ImageFrameInfo[]> => {
  const response = await axios.get(`${API_BASE}/prediction/original-frames`, { params })
  return response.data
}
