import request from '../utils/request'
export async function login(username: string, password: string) {
  return request.post('/auth/login', null, { params: { username, password } })
}
