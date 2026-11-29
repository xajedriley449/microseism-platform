import request from '../utils/request'
import type { MicroseismData } from './dataApi'

export interface TimeSeriesParams {
  start_time?: string
  end_time?: string
  limit?: number
}

export interface CoordinateRange {
  min: number
  max: number
  mean: number
  std: number
}

export interface TimeSeriesResponse {
  data: MicroseismData[]
  time_range: {
    min: string
    max: string
  }
  energy_range: {
    min: number
    max: number
  }
  x_range: CoordinateRange
  y_range: CoordinateRange
  z_range: CoordinateRange
  statistics: {
    total_points: number
    energy_mean: number
    energy_std: number
    energy_p50: number
    energy_p90: number
    energy_p99: number
    coordinate_ranges: {
      x: string
      y: string
      z: string
    }
  }
}

export const getTimeSeriesData = (params?: TimeSeriesParams): Promise<TimeSeriesResponse> => {
  return request({
    url: '/visualize/timeseries',
    method: 'get',
    params
  })
}