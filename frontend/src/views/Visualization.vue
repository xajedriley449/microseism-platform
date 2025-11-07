<template>
  <div class="visualization">
    <SpatialDistribution3D :data="pts" />
    <TimeSeriesChart :data="ts" />
  </div>
</template>
<script setup lang="ts">
import { ref, onMounted } from 'vue'
import SpatialDistribution3D from '../components/charts/SpatialDistribution3D.vue'
import TimeSeriesChart from '../components/charts/TimeSeriesChart.vue'
import { getTimeSeries } from '../services/dataApi'
const pts = ref<any[]>([])
const ts = ref<any>({ t: [], energy: [] })
onMounted(async () => { ts.value = await getTimeSeries() })
</script>
<style>
.visualization { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
</style>
