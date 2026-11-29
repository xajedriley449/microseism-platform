declare module 'three/examples/jsm/controls/OrbitControls.js' {
  import { Camera, EventDispatcher, MOUSE, Object3D, TOUCH, Vector3 } from 'three'

  export class OrbitControls extends EventDispatcher {
    constructor(object: Camera, domElement?: HTMLElement)

    object: Camera
    domElement: HTMLElement | HTMLDocument

    // API
    enabled: boolean
    target: Vector3

    // Rotation
    minPolarAngle: number
    maxPolarAngle: number
    minAzimuthAngle: number
    maxAzimuthAngle: number
    enableRotate: boolean
    rotateSpeed: number

    // Zoom
    enableZoom: boolean
    zoomSpeed: number
    minDistance: number
    maxDistance: number

    // Pan
    enablePan: boolean
    panSpeed: number

    // Damping
    enableDamping: boolean
    dampingFactor: number

    // Auto Rotate
    autoRotate: boolean
    autoRotateSpeed: number

    // Methods
    update(): void
    dispose(): void
    saveState(): void
    reset(): void
  }
}