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
