import { useState, useRef } from 'react'
import axios from 'axios'
import ReactMarkdown from 'react-markdown'

const API_BASE_URL = 'http://localhost:8000'

function App() {
  const [query, setQuery] = useState('')
  const [response, setResponse] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [uploadStatus, setUploadStatus] = useState(null)
  const fileInputRef = useRef(null)
  const eventSourceRef = useRef(null)

  const handleFileUpload = async (e) => {
    const file = e.target.files[0]
    if (!file) return

    setUploading(true)
    setUploadStatus(null)
    setError(null)

    try {
      const formData = new FormData()
      formData.append('file', file)

      const res = await axios.post(`${API_BASE_URL}/ingest`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      })

      setUploadStatus({
        success: true,
        message: `Successfully uploaded ${file.name}. Processed ${res.data.chunks_processed} chunks from ${res.data.documents_processed} documents.`,
      })
    } catch (err) {
      setUploadStatus({
        success: false,
        message: err.response?.data?.detail || err.message || 'Upload failed',
      })
    } finally {
      setUploading(false)
      // Reset file input
      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }
    }
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!query.trim()) return

    setLoading(true)
    setError(null)
    setResponse(null)

    try {
      const res = await axios.post(`${API_BASE_URL}/query`, {
        query: query.trim(),
        top_k: 5,
        use_hybrid: true,
        use_reranker: false,
      })
      setResponse(res.data)
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'An error occurred')
    } finally {
      setLoading(false)
    }
  }

  const handleStreamQuery = (e) => {
    e.preventDefault()
    if (!query.trim()) return

    setLoading(true)
    setError(null)
    setResponse({ answer: '', sources: [] })

    // Close existing event source if any
    if (eventSourceRef.current) {
      eventSourceRef.current.close()
    }

    const eventSource = new EventSource(
      `${API_BASE_URL}/query/stream?query=${encodeURIComponent(query.trim())}&top_k=5&use_hybrid=true`
    )

    eventSourceRef.current = eventSource

    eventSource.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data)
        
        if (data.type === 'sources') {
          setResponse(prev => ({ ...prev, sources: data.data }))
        } else if (data.type === 'token') {
          setResponse(prev => ({
            ...prev,
            answer: prev.answer + data.data,
          }))
        } else if (data.type === 'done') {
          eventSource.close()
          setLoading(false)
        }
      } catch (err) {
        console.error('Error parsing SSE data:', err)
      }
    }

    eventSource.onerror = (err) => {
      console.error('SSE Error:', err)
      setError('Connection error. Please try again.')
      eventSource.close()
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-gray-100">
      <div className="container mx-auto px-4 py-8 max-w-4xl">
        <header className="mb-8">
          <h1 className="text-4xl font-bold text-center text-blue-600 mb-2">
            RAG Document Q&A
          </h1>
          <p className="text-center text-gray-600">
            Upload documents and ask questions to get answers with citations
          </p>
        </header>

        {/* File Upload Section */}
        <div className="bg-white rounded-lg shadow-md p-6 mb-8">
          <h2 className="text-xl font-semibold text-gray-800 mb-4">
            Upload Documents
          </h2>
          <div className="flex items-center gap-4">
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.docx,.md,.markdown"
              onChange={handleFileUpload}
              disabled={uploading}
              className="flex-1 block w-full text-sm text-gray-500
                file:mr-4 file:py-2 file:px-4
                file:rounded-lg file:border-0
                file:text-sm file:font-semibold
                file:bg-blue-50 file:text-blue-700
                hover:file:bg-blue-100
                disabled:opacity-50"
            />
            {uploading && (
              <div className="flex items-center gap-2 text-blue-600">
                <div className="animate-spin rounded-full h-5 w-5 border-b-2 border-blue-600"></div>
                <span>Processing...</span>
              </div>
            )}
          </div>
          {uploadStatus && (
            <div
              className={`mt-4 px-4 py-3 rounded-lg ${
                uploadStatus.success
                  ? 'bg-green-50 border border-green-200 text-green-700'
                  : 'bg-red-50 border border-red-200 text-red-700'
              }`}
            >
              {uploadStatus.message}
            </div>
          )}
        </div>

        {/* Query Form */}
        <form onSubmit={handleSubmit} className="mb-8">
          <div className="flex gap-2">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Ask a question about your documents..."
              className="flex-1 px-4 py-3 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent"
              disabled={loading}
            />
            <button
              type="submit"
              disabled={loading || !query.trim()}
              className="px-6 py-3 bg-blue-600 text-white rounded-lg hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
            >
              {loading ? 'Searching...' : 'Ask'}
            </button>
            <button
              type="button"
              onClick={handleStreamQuery}
              disabled={loading || !query.trim()}
              className="px-6 py-3 bg-green-600 text-white rounded-lg hover:bg-green-700 focus:outline-none focus:ring-2 focus:ring-green-500 focus:ring-offset-2 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
              title="Stream response token by token"
            >
              Stream
            </button>
          </div>
        </form>

        {error && (
          <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg mb-6">
            <strong>Error:</strong> {error}
          </div>
        )}

        {loading && !response?.answer && (
          <div className="bg-white rounded-lg shadow-md p-6 mb-6">
            <div className="flex items-center space-x-2">
              <div className="animate-spin rounded-full h-5 w-5 border-b-2 border-blue-600"></div>
              <span className="text-gray-600">Searching documents and generating answer...</span>
            </div>
          </div>
        )}

        {response && (response.answer || response.sources?.length > 0) && (
          <div className="bg-white rounded-lg shadow-md p-6 mb-6">
            <h2 className="text-xl font-semibold text-gray-800 mb-4">Answer</h2>
            <div className="prose max-w-none mb-6">
              <ReactMarkdown>{response.answer}</ReactMarkdown>
            </div>

            {response.sources && response.sources.length > 0 && (
              <div className="border-t pt-4">
                <h3 className="text-lg font-semibold text-gray-800 mb-3">Sources</h3>
                <div className="space-y-3">
                  {response.sources.map((source, index) => (
                    <div
                      key={index}
                      className="bg-gray-50 rounded-lg p-4 border border-gray-200"
                    >
                      <div className="flex items-center gap-2 mb-2">
                        <span className="inline-flex items-center justify-center w-6 h-6 bg-blue-100 text-blue-600 rounded-full text-sm font-medium">
                          {index + 1}
                        </span>
                        <span className="font-medium text-gray-700">
                          {source.source_file}
                        </span>
                        {source.page_number && (
                          <span className="text-sm text-gray-500">
                            • Page {source.page_number}
                          </span>
                        )}
                      </div>
                      <p className="text-sm text-gray-600 line-clamp-3">
                        {source.text_preview}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {!response && !loading && !error && (
          <div className="bg-white rounded-lg shadow-md p-8 text-center">
            <div className="text-gray-400 mb-4">
              <svg
                className="mx-auto h-16 w-16"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={1.5}
                  d="M8.228 9c.549-1.165 2.03-2 3.772-2 2.21 0 4 1.343 4 3 0 1.4-1.278 2.575-3.006 2.907-.542.104-.994.54-.994 1.093m0 3h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
                />
              </svg>
            </div>
            <h3 className="text-lg font-medium text-gray-900 mb-2">
              Ready to help
            </h3>
            <p className="text-gray-500">
              Upload your documents and ask questions to get instant answers with citations.
            </p>
          </div>
        )}
      </div>
    </div>
  )
}

export default App
