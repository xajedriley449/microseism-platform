<template>
  <div>
    <h2>预测分析</h2>
    <PredictionForm @submit="onSubmit" />
  </div>
</template>
<script setup lang="ts">
import PredictionForm from '../components/forms/PredictionForm.vue'
import { createPredict } from '../services/predictionApi'
const onSubmit = async (ids: number[]) => {
  const res = await createPredict({ input_ids: ids })
  console.log('predict result', res)
}
</script>
