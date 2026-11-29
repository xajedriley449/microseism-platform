import { createRouter, createWebHistory } from 'vue-router'

const Home = () => import('./views/Home.vue')
const DataManagement = () => import('./views/DataManagement.vue')
const CADManagement = () => import('./views/CADManagement.vue')
const Prediction = () => import('./views/Prediction.vue')
const Visualization = () => import('./views/Visualization.vue')
const RealTimeMonitor = () => import('./views/RealTimeMonitor.vue')
const UserManagement = () => import('./views/UserManagement.vue')

export default createRouter({
  history: createWebHistory(),
  routes: [
    { 
      path: '/', 
      name: 'Home',
      component: Home  // ✅ 改为首页
    },
    { 
      path: '/data', 
      name: 'DataManagement',
      component: DataManagement 
    },
    { 
      path: '/cad', 
      name: 'CADManagement',
      component: CADManagement 
    },
    { 
      path: '/predict', 
      name: 'Prediction',
      component: Prediction 
    },
    { 
      path: '/viz', 
      name: 'Visualization',
      component: Visualization 
    },
    { 
      path: '/realtime', 
      name: 'RealTimeMonitor',
      component: RealTimeMonitor 
    },
    { 
      path: '/users', 
      name: 'UserManagement',
      component: UserManagement 
    }
  ]
})