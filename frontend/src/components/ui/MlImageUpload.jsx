import { useEffect, useRef, useState } from 'react'
import axiosClient from '../../api/axiosClient.js'
import Alert from './Alert.jsx'
import Button from './Button.jsx'
import Loader from './Loader.jsx'

const MAX_BYTES = 5 * 1024 * 1024
const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/webp']

function formatCategory(code) {
  if (!code) return 'Unknown'
  return code
    .toLowerCase()
    .split('_')
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ')
}

/**
 * Upload-only (no webcam/camera capture) ML 2.0 verification dropzone.
 */
function MlImageUpload({
  photo,
  onPhotoChange,
  mlResult,
  onMlResultChange,
  manualReviewConfirmed,
  onManualReviewConfirmedChange
}) {
  const fileInputRef = useRef(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [isDragging, setIsDragging] = useState(false)
  const [analyzing, setAnalyzing] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [apiError, setApiError] = useState(null)
  const [fileError, setFileError] = useState(null)

  useEffect(() => {
    if (!photo) {
      setPreviewUrl(null)
      return
    }
    const url = URL.createObjectURL(photo)
    setPreviewUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [photo])

  async function analyzeFile(file) {
    setAnalyzing(true)
    setUploadProgress(0)
    setApiError(null)
    onMlResultChange(null)
    onManualReviewConfirmedChange(false)

    try {
      const formData = new FormData()
      formData.append('file', file)
      const res = await axiosClient.post('/api/ml/analyze', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        onUploadProgress: (evt) => {
          if (evt.total) {
            setUploadProgress(Math.round((evt.loaded * 100) / evt.total))
          }
        }
      })
      onMlResultChange(res.data)
    } catch (err) {
      const serverData = err.response?.data
      if (serverData && serverData.status === 'IMAGE_QUALITY_ISSUE') {
        onMlResultChange(serverData)
      } else {
        setApiError(
          serverData?.message ||
            serverData?.reason ||
            'Failed to analyze image. Please retry or replace the image.'
        )
      }
    } finally {
      setAnalyzing(false)
    }
  }

  function handleSelectedFile(file) {
    setFileError(null)
    setApiError(null)
    if (!file) return
    if (!ALLOWED_TYPES.includes(file.type)) {
      setFileError('Unsupported format. Please upload a JPG, PNG, or WEBP image.')
      return
    }
    if (file.size > MAX_BYTES) {
      setFileError('Image exceeds the 5 MB size limit.')
      return
    }
    onPhotoChange(file)
    analyzeFile(file)
  }

  function handleDrop(e) {
    e.preventDefault()
    setIsDragging(false)
    const file = e.dataTransfer?.files?.[0]
    if (file) handleSelectedFile(file)
  }

  function handleRemove() {
    onPhotoChange(null)
    onMlResultChange(null)
    onManualReviewConfirmedChange(false)
    setApiError(null)
    setFileError(null)
    setUploadProgress(0)
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  function renderResultBanner() {
    if (analyzing) {
      return (
        <div className="mt-3 p-3 border rounded bg-light">
          <Loader message={`Uploading & analyzing image (${uploadProgress}%)...`} />
        </div>
      )
    }

    if (apiError) {
      return (
        <Alert variant="danger" className="mt-3 mb-0">
          <div className="fw-semibold">Analysis Error</div>
          <div className="small mb-2">{apiError}</div>
          <div className="d-flex gap-2">
            <Button type="button" size="sm" variant="outline" onClick={() => photo && analyzeFile(photo)}>
              Retry Analysis
            </Button>
            <Button type="button" size="sm" variant="outline" onClick={() => fileInputRef.current?.click()}>
              Replace Image
            </Button>
          </div>
        </Alert>
      )
    }

    if (!mlResult) return null

    const confPct = Math.round((mlResult.confidence ?? 0) * 100)
    const status = mlResult.status

    if (status === 'DETECTED') {
      return (
        <Alert variant="success" className="mt-3 mb-0">
          <div className="d-flex justify-content-between align-items-center flex-wrap gap-2">
            <strong>Water Problem Detected: {formatCategory(mlResult.problemType)}</strong>
            <span className="badge bg-success">Confidence: {confPct}%</span>
          </div>
          <div className="small mt-1">{mlResult.reason}</div>
          <div className="small text-muted mt-1">Model: {mlResult.modelVersion}</div>
        </Alert>
      )
    }

    if (status === 'NO_WATER_PROBLEM') {
      return (
        <Alert variant="warning" className="mt-3 mb-0">
          <div className="d-flex justify-content-between align-items-center flex-wrap gap-2">
            <strong>Normal Water Scene (No Problem Detected)</strong>
            <span className="badge bg-warning text-dark">Confidence: {confPct}%</span>
          </div>
          <div className="small mt-1">
            {mlResult.reason || 'This appears to be a normal water-related scene without an infrastructure issue.'}
          </div>
          <div className="mt-2">
            <Button type="button" size="sm" variant="outline" onClick={() => fileInputRef.current?.click()}>
              Replace Image
            </Button>
          </div>
        </Alert>
      )
    }

    if (status === 'UNRELATED') {
      return (
        <Alert variant="danger" className="mt-3 mb-0">
          <div className="d-flex justify-content-between align-items-center flex-wrap gap-2">
            <strong>Unrelated Image Rejected</strong>
            <span className="badge bg-danger">Confidence: {confPct}%</span>
          </div>
          <div className="small mt-1">
            The uploaded image does not appear to contain a reportable water problem. Please upload a clear photo of the water issue.
          </div>
          <div className="mt-2">
            <Button type="button" size="sm" variant="outline" onClick={() => fileInputRef.current?.click()}>
              Replace Image
            </Button>
          </div>
        </Alert>
      )
    }

    if (status === 'IMAGE_QUALITY_ISSUE') {
      return (
        <Alert variant="danger" className="mt-3 mb-0">
          <div className="d-flex justify-content-between align-items-center flex-wrap gap-2">
            <strong>Poor Image Quality ({formatCategory(mlResult.qualityStatus)})</strong>
          </div>
          <div className="small mt-1">{mlResult.reason}</div>
          <div className="mt-2">
            <Button type="button" size="sm" variant="outline" onClick={() => fileInputRef.current?.click()}>
              Upload Clearer Photo
            </Button>
          </div>
        </Alert>
      )
    }

    return (
      <Alert variant="warning" className="mt-3 mb-0">
        <div className="d-flex justify-content-between align-items-center flex-wrap gap-2">
          <strong>Uncertain Result</strong>
          <span className="badge bg-secondary">Confidence: {confPct}%</span>
        </div>
        <div className="small mt-1">
          {mlResult.reason || 'The image is ambiguous or lacks sufficient visual evidence.'}
        </div>
        <div className="form-check mt-2">
          <input
            className="form-check-input"
            type="checkbox"
            id="confirmManualReview"
            checked={manualReviewConfirmed}
            onChange={(e) => onManualReviewConfirmedChange(e.target.checked)}
          />
          <label className="form-check-label small fw-medium" htmlFor="confirmManualReview">
            Route this report for authorized coordinator manual review
          </label>
        </div>
        <div className="mt-2 d-flex gap-2">
          <Button type="button" size="sm" variant="outline" onClick={() => fileInputRef.current?.click()}>
            Upload Clearer Photo
          </Button>
          <Button type="button" size="sm" variant="outline" onClick={() => photo && analyzeFile(photo)}>
            Retry Analysis
          </Button>
        </div>
      </Alert>
    )
  }

  return (
    <div className="mb-4">
      <label className="form-label fw-medium">
        Photo Evidence (JPG/PNG/WEBP, max 5 MB — verified by AquaSentinel ML 2.0)
      </label>

      <input
        ref={fileInputRef}
        type="file"
        className="d-none"
        accept="image/jpeg,image/png,image/webp"
        onChange={(e) => handleSelectedFile(e.target.files?.[0] || null)}
      />

      {!photo ? (
        <div
          role="button"
          tabIndex={0}
          onDragOver={(e) => {
            e.preventDefault()
            setIsDragging(true)
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click()
          }}
          className={`p-4 text-center border rounded-3 ${
            isDragging ? 'border-primary bg-light' : 'border-secondary-subtle'
          }`}
          style={{ borderStyle: 'dashed', cursor: 'pointer' }}
        >
          <div className="fw-semibold mb-1">Drag and drop an image here</div>
          <div className="small text-muted mb-3">
            Upload an existing photo from your device (JPG, PNG, or WEBP up to 5 MB)
          </div>
          <Button type="button" variant="outline" size="sm">
            Select Image File
          </Button>
        </div>
      ) : (
        <div className="p-3 border rounded-3">
          <div className="d-flex align-items-start gap-3 flex-wrap">
            {previewUrl && (
              <img
                src={previewUrl}
                alt="Selected evidence preview"
                style={{ maxWidth: '180px', maxHeight: '140px', objectFit: 'cover' }}
                className="rounded border"
              />
            )}
            <div className="flex-grow-1">
              <div className="fw-medium text-break">{photo.name}</div>
              <div className="small text-muted mb-2">{(photo.size / 1024).toFixed(1)} KB</div>
              <div className="d-flex gap-2 flex-wrap">
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  disabled={analyzing}
                  onClick={() => fileInputRef.current?.click()}
                >
                  Replace Image
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  disabled={analyzing}
                  onClick={handleRemove}
                >
                  Remove
                </Button>
              </div>
            </div>
          </div>
        </div>
      )}

      {fileError && (
        <Alert variant="danger" className="mt-2 mb-0 py-2 small">
          {fileError}
        </Alert>
      )}
      {renderResultBanner()}
    </div>
  )
}

export default MlImageUpload
