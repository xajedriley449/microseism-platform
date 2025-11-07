<template>
  <div>
    <input v-model="ids" placeholder="输入ID，以逗号分隔"/>
    <button @click="submit">提交预测</button>
  </div>
</template>
<script setup lang="ts">
import { ref } from 'vue'
const emit = defineEmits(['submit'])
const ids = ref('')
const submit = () => {
  const arr = ids.value.split(',').map(v => parseInt(v.trim())).filter(v => !isNaN(v))
  emit('submit', arr)
}
</script>
