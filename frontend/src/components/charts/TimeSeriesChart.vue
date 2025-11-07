<template>
  <div>
    <h3>时间序列</h3>
    <pre>{{ data }}</pre>
  </div>
</template>
<script setup lang="ts">
defineProps<{ data: any }>()
</script>
