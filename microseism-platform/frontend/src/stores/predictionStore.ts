import { defineStore } from 'pinia'
export const usePredictionStore = defineStore('prediction', { state: () => ({ results: [] as any[] }) })
