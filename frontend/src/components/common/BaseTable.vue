<template>
  <table border="1" cellspacing="0" cellpadding="6">
    <thead><tr><th v-for="h in headers" :key="h">{{ h }}</th></tr></thead>
    <tbody>
      <tr v-for="(r, i) in rows" :key="i">
        <td v-for="(v, k) in r" :key="k">{{ v }}</td>
      </tr>
    </tbody>
  </table>
</template>
<script setup lang="ts">
defineProps<{ rows: any[] }>()
const headers = Object.keys((defineProps as any).rows?.[0] || { id: 'ID' })
</script>
