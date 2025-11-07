import request from '../utils/request'
export async function createPredict(payload: { input_ids: number[] }) {
  return request.post('/predict', payload)
}
