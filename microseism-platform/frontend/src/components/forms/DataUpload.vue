<template>
  <div>
    <input type="file" @change="onFile" />
    <button @click="upload" :disabled="!file">上传</button>
  </div>
</template>
<script setup lang="ts">
import { ref } from 'vue'
import { uploadData } from '../../services/dataApi'
const emit = defineEmits(['uploaded'])
const file = ref<File | null>(null)
const onFile = (e: any) => { file.value = e.target.files?.[0] || null }
const upload = async () => {
  if (!file.value) return
  await uploadData(file.value)
  emit('uploaded')
}
</script>
