import { useState, useRef, useCallback, useEffect } from "react";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import { ScrollArea } from "@/components/ui/scroll-area";
import { toast } from "sonner";
import {
  Upload,
  Video,
  Camera,
  Play,
  Pause,
  AlertTriangle,
  Shield,
  ShieldAlert,
  ShieldCheck,
  Clock,
  FileVideo,
  Download,
  RefreshCw,
  Eye,
  Loader2,
  BarChart3,
  Settings,
  Bell,
  Home,
  MonitorPlay,
  Scan,
  TrendingUp,
  XCircle,
  Activity,
} from "lucide-react";

// TensorFlow.js models
import {
  loadModel,
  isModelLoaded,
  analyzeFrame,
  analyzeVideo,
  CRIME_TYPES,
  type DetectionResult,
  type CrimeType,
} from "@/lib/tfModel";

// Motion detection
import {
  detectMotion,
  drawMotionBoxes,
  resetMotionDetection,
  getMotionSummary,
  type MotionRegion,
  type MotionFrame,
} from "@/lib/motionDetection";

// Types
interface TimeSegment {
  start: string;
  end: string;
  startSeconds: number;
  endSeconds: number;
  description: string;
  descriptionAr: string;
  type: "suspicious" | "crime";
  crimeType: CrimeType;
  crimeTypeAr: string;
  confidence: number;
}

interface AnalysisResult {
  isSuspicious: boolean;
  isCrime: boolean;
  crimeType: CrimeType;
  crimeTypeAr: string;
  classification: string;
  classificationAr: string;
  confidence: number;
  timestamp: string;
  caption: string;
  captionAr: string;
  timeSegments: TimeSegment[];
  frameResults: DetectionResult[];
  motionRegions: MotionRegion[];
}

// Sample videos
const SAMPLE_VIDEOS = [
  { name: "حادثة إطلاق نار", nameEn: "Shooting Incident", file: "/samples/Shooting001_x264.mp4", type: "Shooting" },
  { name: "حادثة سرقة", nameEn: "Robbery Incident", file: "/samples/Robbery001_x264.mp4", type: "Robbery" },
];

// Stats Card Component
function StatsCard({ 
  title, 
  value, 
  icon: Icon, 
  trend, 
  color = "emerald" 
}: { 
  title: string; 
  value: string | number; 
  icon: React.ElementType; 
  trend?: string;
  color?: "emerald" | "red" | "amber" | "blue";
}) {
  const colorClasses = {
    emerald: "from-emerald-500/20 to-emerald-600/10 border-emerald-500/30 text-emerald-400",
    red: "from-red-500/20 to-red-600/10 border-red-500/30 text-red-400",
    amber: "from-amber-500/20 to-amber-600/10 border-amber-500/30 text-amber-400",
    blue: "from-blue-500/20 to-blue-600/10 border-blue-500/30 text-blue-400",
  };

  return (
    <Card className={`bg-gradient-to-br ${colorClasses[color]} border`}>
      <CardContent className="p-4">
        <div className="flex items-center justify-between">
          <div>
            <p className="text-sm text-slate-400">{title}</p>
            <p className="text-2xl font-bold text-white mt-1">{value}</p>
            {trend && (
              <p className="text-xs text-slate-500 mt-1 flex items-center gap-1">
                <TrendingUp className="h-3 w-3" />
                {trend}
              </p>
            )}
          </div>
          <div className={`p-3 rounded-xl bg-slate-800/50`}>
            <Icon className={`h-6 w-6 ${colorClasses[color].split(' ').pop()}`} />
          </div>
        </div>
      </CardContent>
    </Card>
  );
}

// Sidebar Navigation
function Sidebar({ activeTab, onTabChange }: { activeTab: string; onTabChange: (tab: string) => void }) {
  const navItems = [
    { id: "dashboard", icon: Home, label: "لوحة التحكم" },
    { id: "analysis", icon: Scan, label: "التحليل" },
    { id: "alerts", icon: Bell, label: "التنبيهات" },
    { id: "settings", icon: Settings, label: "الإعدادات" },
  ];

  return (
    <div className="w-20 lg:w-64 bg-slate-900 border-l border-slate-700 flex flex-col h-screen fixed right-0 top-0 z-40">
      {/* Logo */}
      <div className="p-4 border-b border-slate-700">
        <div className="flex items-center gap-3 justify-center lg:justify-start">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-emerald-500 to-teal-600 flex items-center justify-center">
            <Shield className="h-6 w-6 text-white" />
          </div>
          <div className="hidden lg:block">
            <h1 className="text-xl font-bold text-white">حِرْز</h1>
            <p className="text-xs text-slate-400">نظام كشف السلوك</p>
          </div>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 p-4">
        <ul className="space-y-2">
          {navItems.map((item) => (
            <li key={item.id}>
              <button
                onClick={() => onTabChange(item.id)}
                className={`w-full flex items-center gap-3 px-4 py-3 rounded-xl transition-all ${
                  activeTab === item.id
                    ? "bg-emerald-500/20 text-emerald-400 border border-emerald-500/30"
                    : "text-slate-400 hover:bg-slate-800 hover:text-white"
                }`}
              >
                <item.icon className="h-5 w-5" />
                <span className="hidden lg:block">{item.label}</span>
              </button>
            </li>
          ))}
        </ul>
      </nav>

      {/* Status */}
      <div className="p-4 border-t border-slate-700">
        <div className="flex items-center gap-2 justify-center lg:justify-start">
          <div className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
          <span className="text-xs text-slate-400 hidden lg:block">النظام نشط</span>
        </div>
      </div>
    </div>
  );
}

// Video Analysis Panel with Motion-Based Bounding Boxes
function VideoAnalysisPanel({
  onAnalysisComplete,
  onMotionDetected,
}: {
  onAnalysisComplete: (result: AnalysisResult) => void;
  onMotionDetected: (frame: MotionFrame) => void;
}) {
  const [selectedVideo, setSelectedVideo] = useState<string | null>(null);
  const [selectedVideoName, setSelectedVideoName] = useState<string>("");
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [isLoadingModel, setIsLoadingModel] = useState(false);
  const [progress, setProgress] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const animationRef = useRef<number | null>(null);

  // Load model on mount
  useEffect(() => {
    const initModel = async () => {
      if (!isModelLoaded()) {
        setIsLoadingModel(true);
        await loadModel();
        setIsLoadingModel(false);
      }
    };
    initModel();
  }, []);

  // Real-time motion detection during video playback
  const detectMotionFrame = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const overlay = overlayCanvasRef.current;
    
    if (!video || !canvas || !overlay || video.paused || video.ended) {
      return;
    }

    const ctx = canvas.getContext("2d");
    const overlayCtx = overlay.getContext("2d");
    
    if (!ctx || !overlayCtx) return;

    // Set canvas size
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    overlay.width = video.clientWidth;
    overlay.height = video.clientHeight;

    // Draw current frame
    ctx.drawImage(video, 0, 0);

    // Detect motion
    const motionFrame = detectMotion(canvas, ctx);
    onMotionDetected(motionFrame);

    // Clear overlay and draw motion boxes
    overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
    
    const scaleX = video.clientWidth / video.videoWidth;
    const scaleY = video.clientHeight / video.videoHeight;
    
    drawMotionBoxes(overlayCtx, motionFrame.regions, { x: scaleX, y: scaleY });

    // Continue animation
    animationRef.current = requestAnimationFrame(detectMotionFrame);
  }, [onMotionDetected]);

  // Handle video play/pause
  const handleVideoPlay = () => {
    setIsPlaying(true);
    resetMotionDetection();
    animationRef.current = requestAnimationFrame(detectMotionFrame);
  };

  const handleVideoPause = () => {
    setIsPlaying(false);
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
      animationRef.current = null;
    }
  };

  const handleVideoEnded = () => {
    setIsPlaying(false);
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
      animationRef.current = null;
    }
  };

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
    };
  }, []);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      if (!file.type.includes("video")) {
        toast.error("يرجى رفع ملف فيديو (mp4, avi)");
        return;
      }
      setUploadedFile(file);
      setSelectedVideo(URL.createObjectURL(file));
      setSelectedVideoName(file.name);
      resetMotionDetection();
    }
  };

  const handleSampleSelect = (videoPath: string, videoName: string) => {
    setSelectedVideo(videoPath);
    setSelectedVideoName(videoName);
    setUploadedFile(null);
    resetMotionDetection();
  };

  const extractFramesAndAnalyze = async () => {
    if (!selectedVideo) {
      toast.error("يرجى اختيار فيديو أولاً");
      return;
    }

    if (!isModelLoaded()) {
      setIsLoadingModel(true);
      await loadModel();
      setIsLoadingModel(false);
    }

    setIsAnalyzing(true);
    setProgress(0);
    resetMotionDetection();

    try {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      
      if (!video || !canvas) {
        throw new Error("الفيديو غير متاح");
      }

      // Pause video during analysis
      video.pause();
      handleVideoPause();

      await new Promise<void>((resolve) => {
        if (video.readyState >= 2) {
          resolve();
        } else {
          video.onloadeddata = () => resolve();
        }
      });

      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("Canvas context not available");

      const duration = video.duration;
      const fps = 2;
      const totalFrames = Math.floor(duration * fps);
      const frameInterval = 1 / fps;

      const frames: Array<{ element: HTMLCanvasElement; timestamp: number }> = [];
      const allMotionRegions: MotionRegion[] = [];

      // Extract frames and detect motion
      for (let i = 0; i < Math.min(totalFrames, 60); i++) {
        const timestamp = i * frameInterval;
        video.currentTime = timestamp;

        await new Promise<void>((resolve) => {
          video.onseeked = () => {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            ctx.drawImage(video, 0, 0);
            
            // Detect motion in this frame
            const motionFrame = detectMotion(canvas, ctx);
            if (motionFrame.regions.length > 0) {
              allMotionRegions.push(...motionFrame.regions);
              onMotionDetected(motionFrame);
            }
            
            const frameCopy = document.createElement('canvas');
            frameCopy.width = canvas.width;
            frameCopy.height = canvas.height;
            const frameCtx = frameCopy.getContext('2d');
            if (frameCtx) {
              frameCtx.drawImage(canvas, 0, 0);
              frames.push({ element: frameCopy, timestamp });
            }
            
            setProgress(Math.round((i / totalFrames) * 50));
            resolve();
          };
        });
      }

      setProgress(60);
      
      const { results, summary } = await analyzeVideo(frames, selectedVideoName);
      
      setProgress(90);

      // Create time segments
      const timeSegments: TimeSegment[] = [];
      let currentSegment: TimeSegment | null = null;

      for (const result of results) {
        if (result.isSuspicious || result.isCrime) {
          if (!currentSegment) {
            currentSegment = {
              start: result.timestamp,
              end: result.timestamp,
              startSeconds: result.timestampSeconds,
              endSeconds: result.timestampSeconds,
              description: result.classification,
              descriptionAr: result.classificationAr,
              type: result.isCrime ? "crime" : "suspicious",
              crimeType: result.crimeType,
              crimeTypeAr: result.crimeTypeAr,
              confidence: result.confidence,
            };
          } else {
            currentSegment.end = result.timestamp;
            currentSegment.endSeconds = result.timestampSeconds;
            if (result.isCrime) {
              currentSegment.type = "crime";
              currentSegment.crimeType = result.crimeType;
              currentSegment.crimeTypeAr = result.crimeTypeAr;
            }
            currentSegment.confidence = Math.max(currentSegment.confidence, result.confidence);
          }
        } else if (currentSegment) {
          currentSegment.description = currentSegment.type === "crime"
            ? `${CRIME_TYPES[currentSegment.crimeType].en} detected`
            : "Suspicious behavior observed";
          currentSegment.descriptionAr = currentSegment.type === "crime"
            ? `تم اكتشاف ${currentSegment.crimeTypeAr}`
            : "تم رصد سلوك مشبوه";
          timeSegments.push(currentSegment);
          currentSegment = null;
        }
      }

      if (currentSegment) {
        currentSegment.description = currentSegment.type === "crime"
          ? `${CRIME_TYPES[currentSegment.crimeType].en} detected`
          : "Suspicious behavior observed";
        currentSegment.descriptionAr = currentSegment.type === "crime"
          ? `تم اكتشاف ${currentSegment.crimeTypeAr}`
          : "تم رصد سلوك مشبوه";
        timeSegments.push(currentSegment);
      }

      // Generate caption
      let caption = "";
      let captionAr = "";
      
      const hasSuspiciousMotion = allMotionRegions.some(r => r.isSuspicious);
      
      if (summary.isCrime) {
        caption = `${CRIME_TYPES[summary.dominantCrimeType].en} detected with ${(summary.maxConfidence * 100).toFixed(0)}% confidence at ${summary.crimeTimestamp}.`;
        captionAr = `تم اكتشاف ${summary.dominantCrimeTypeAr} بنسبة ثقة ${(summary.maxConfidence * 100).toFixed(0)}% في الوقت ${summary.crimeTimestamp}.`;
      } else if (summary.isSuspicious || hasSuspiciousMotion) {
        caption = "Suspicious behavior detected in this video.";
        captionAr = "تم رصد سلوك مشبوه في هذا الفيديو.";
      } else {
        caption = "No suspicious or criminal activity detected.";
        captionAr = "لم يتم اكتشاف أي نشاط مشبوه أو إجرامي.";
      }

      const analysisResult: AnalysisResult = {
        isSuspicious: summary.isSuspicious || hasSuspiciousMotion,
        isCrime: summary.isCrime,
        crimeType: summary.dominantCrimeType,
        crimeTypeAr: summary.dominantCrimeTypeAr,
        classification: summary.isCrime ? `Crime: ${CRIME_TYPES[summary.dominantCrimeType].en}` : "Normal",
        classificationAr: summary.isCrime ? `جريمة: ${summary.dominantCrimeTypeAr}` : "طبيعي",
        confidence: summary.maxConfidence,
        timestamp: summary.crimeTimestamp,
        caption,
        captionAr,
        timeSegments,
        frameResults: results,
        motionRegions: allMotionRegions.filter(r => r.isSuspicious),
      };

      onAnalysisComplete(analysisResult);
      setIsAnalyzing(false);
      setProgress(100);
      toast.success("اكتمل التحليل!");

    } catch (error) {
      console.error("Error analyzing video:", error);
      toast.error("فشل تحليل الفيديو");
      setIsAnalyzing(false);
      setProgress(0);
    }
  };

  return (
    <div className="space-y-4">
      {/* Model Loading Status */}
      {isLoadingModel && (
        <Card className="bg-blue-500/10 border-blue-500/30">
          <CardContent className="p-4 flex items-center gap-3">
            <Loader2 className="h-5 w-5 animate-spin text-blue-400" />
            <span className="text-blue-400">جاري تحميل نماذج الذكاء الاصطناعي...</span>
          </CardContent>
        </Card>
      )}

      {/* Video Preview with Motion Overlay */}
      <Card className="bg-slate-800/50 border-slate-700">
        <CardHeader className="pb-2">
          <CardTitle className="text-white flex items-center gap-2 text-base">
            <MonitorPlay className="h-5 w-5 text-emerald-400" />
            معاينة الفيديو
            {isPlaying && (
              <Badge className="bg-red-500 animate-pulse mr-2">
                <span className="w-2 h-2 bg-white rounded-full ml-1 inline-block" />
                تتبع الحركة
              </Badge>
            )}
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="relative aspect-video bg-slate-900 rounded-lg overflow-hidden">
            {selectedVideo ? (
              <>
                <video
                  ref={videoRef}
                  src={selectedVideo}
                  className="w-full h-full object-contain"
                  controls
                  crossOrigin="anonymous"
                  onPlay={handleVideoPlay}
                  onPause={handleVideoPause}
                  onEnded={handleVideoEnded}
                />
                <canvas
                  ref={overlayCanvasRef}
                  className="absolute inset-0 pointer-events-none"
                />
              </>
            ) : (
              <div className="absolute inset-0 flex items-center justify-center">
                <div className="text-center">
                  <Video className="h-16 w-16 text-slate-600 mx-auto mb-4" />
                  <p className="text-slate-400">اختر فيديو للتحليل</p>
                </div>
              </div>
            )}
          </div>
          <canvas ref={canvasRef} className="hidden" />
        </CardContent>
      </Card>

      {/* Sample Videos */}
      <Card className="bg-slate-800/50 border-slate-700">
        <CardHeader className="pb-2">
          <CardTitle className="text-white flex items-center gap-2 text-base">
            <FileVideo className="h-5 w-5 text-emerald-400" />
            فيديوهات نموذجية
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-2 gap-3">
            {SAMPLE_VIDEOS.map((video) => (
              <Button
                key={video.file}
                variant="outline"
                size="sm"
                className={`h-auto py-3 flex flex-col items-center gap-1 ${
                  selectedVideo === video.file
                    ? "border-emerald-500 bg-emerald-500/10 text-emerald-400"
                    : "border-slate-600 hover:border-slate-500 text-slate-300"
                }`}
                onClick={() => handleSampleSelect(video.file, video.nameEn)}
              >
                <Video className="h-5 w-5" />
                <span className="text-xs">{video.name}</span>
              </Button>
            ))}
          </div>
        </CardContent>
      </Card>

      {/* Upload Custom Video */}
      <Card className="bg-slate-800/50 border-slate-700">
        <CardContent className="p-4">
          <input
            type="file"
            ref={fileInputRef}
            accept="video/mp4,video/avi,video/x-msvideo"
            onChange={handleFileUpload}
            className="hidden"
          />
          <Button
            variant="outline"
            className="w-full h-16 border-dashed border-2 border-slate-600 hover:border-emerald-500 text-slate-400"
            onClick={() => fileInputRef.current?.click()}
          >
            <div className="flex items-center gap-3">
              <Upload className="h-5 w-5" />
              <span className="text-sm">
                {uploadedFile ? uploadedFile.name : "رفع فيديو مخصص"}
              </span>
            </div>
          </Button>
        </CardContent>
      </Card>

      {/* Analyze Button */}
      <Button
        size="lg"
        className="w-full bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-700 hover:to-teal-700"
        onClick={extractFramesAndAnalyze}
        disabled={!selectedVideo || isAnalyzing || isLoadingModel}
      >
        {isAnalyzing ? (
          <>
            <Loader2 className="h-5 w-5 ml-2 animate-spin" />
            جاري التحليل... {progress}%
          </>
        ) : (
          <>
            <Scan className="h-5 w-5 ml-2" />
            تحليل الفيديو
          </>
        )}
      </Button>

      {/* Progress */}
      {isAnalyzing && (
        <div className="space-y-2">
          <Progress value={progress} className="h-2" />
          <p className="text-xs text-slate-400 text-center">
            جاري معالجة إطارات الفيديو وتتبع الحركة...
          </p>
        </div>
      )}
    </div>
  );
}

// Webcam Analysis Panel with Motion-Based Bounding Boxes
function WebcamAnalysisPanel({
  onAnalysisUpdate,
  onMotionDetected,
}: {
  onAnalysisUpdate: (result: DetectionResult | null) => void;
  onMotionDetected: (frame: MotionFrame) => void;
}) {
  const [isStreaming, setIsStreaming] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [isLoadingModel, setIsLoadingModel] = useState(false);
  const [latestResult, setLatestResult] = useState<DetectionResult | null>(null);
  const [motionLevel, setMotionLevel] = useState<string>("منخفض");
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const animationRef = useRef<number | null>(null);
  const analysisIntervalRef = useRef<NodeJS.Timeout | null>(null);

  useEffect(() => {
    const initModel = async () => {
      if (!isModelLoaded()) {
        setIsLoadingModel(true);
        await loadModel();
        setIsLoadingModel(false);
      }
    };
    initModel();
  }, []);

  const detectMotionFrame = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const overlay = overlayCanvasRef.current;
    
    if (!video || !canvas || !overlay || !isStreaming) {
      return;
    }

    const ctx = canvas.getContext("2d");
    const overlayCtx = overlay.getContext("2d");
    
    if (!ctx || !overlayCtx) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    overlay.width = video.clientWidth;
    overlay.height = video.clientHeight;

    ctx.drawImage(video, 0, 0);

    const motionFrame = detectMotion(canvas, ctx);
    const summary = getMotionSummary(motionFrame);
    setMotionLevel(summary.overallMotionLevel);
    onMotionDetected(motionFrame);

    overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
    
    const scaleX = video.clientWidth / video.videoWidth;
    const scaleY = video.clientHeight / video.videoHeight;
    
    drawMotionBoxes(overlayCtx, motionFrame.regions, { x: scaleX, y: scaleY });

    if (isStreaming) {
      animationRef.current = requestAnimationFrame(detectMotionFrame);
    }
  }, [isStreaming, onMotionDetected]);

  const startWebcam = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
        audio: false,
      });
      
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        streamRef.current = stream;
        setIsStreaming(true);
        resetMotionDetection();
        
        // Start motion detection after video loads
        videoRef.current.onloadedmetadata = () => {
          animationRef.current = requestAnimationFrame(detectMotionFrame);
        };
      }
    } catch (error) {
      console.error("Error accessing webcam:", error);
      toast.error("تعذر الوصول إلى الكاميرا");
    }
  };

  const stopWebcam = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
      animationRef.current = null;
    }
    if (analysisIntervalRef.current) {
      clearInterval(analysisIntervalRef.current);
      analysisIntervalRef.current = null;
    }
    setIsStreaming(false);
    setIsAnalyzing(false);
    setLatestResult(null);
    onAnalysisUpdate(null);
    resetMotionDetection();
  };

  const startAnalysis = async () => {
    if (!videoRef.current || !canvasRef.current) return;

    if (!isModelLoaded()) {
      setIsLoadingModel(true);
      await loadModel();
      setIsLoadingModel(false);
    }

    setIsAnalyzing(true);
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");

    if (!ctx) return;

    // Periodic behavior analysis
    analysisIntervalRef.current = setInterval(async () => {
      if (video.readyState >= 2) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        ctx.drawImage(video, 0, 0);
        
        try {
          const result = await analyzeFrame(canvas, 0, true);
          setLatestResult(result);
          onAnalysisUpdate(result);
        } catch (error) {
          console.error("Analysis error:", error);
        }
      }
    }, 1000);
  };

  const stopAnalysis = () => {
    if (analysisIntervalRef.current) {
      clearInterval(analysisIntervalRef.current);
      analysisIntervalRef.current = null;
    }
    setIsAnalyzing(false);
  };

  useEffect(() => {
    return () => {
      stopWebcam();
    };
  }, []);

  return (
    <div className="space-y-4">
      {isLoadingModel && (
        <Card className="bg-blue-500/10 border-blue-500/30">
          <CardContent className="p-4 flex items-center gap-3">
            <Loader2 className="h-5 w-5 animate-spin text-blue-400" />
            <span className="text-blue-400">جاري تحميل النماذج...</span>
          </CardContent>
        </Card>
      )}

      {/* Webcam Preview with Motion Boxes */}
      <Card className="bg-slate-800/50 border-slate-700">
        <CardHeader className="pb-2">
          <CardTitle className="text-white flex items-center gap-2 text-base">
            <Camera className="h-5 w-5 text-emerald-400" />
            البث المباشر
            {isStreaming && (
              <Badge className="bg-red-500 animate-pulse mr-2">
                <span className="w-2 h-2 bg-white rounded-full ml-1 inline-block" />
                مباشر
              </Badge>
            )}
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="relative aspect-video bg-slate-900 rounded-lg overflow-hidden">
            {isStreaming ? (
              <>
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  className="w-full h-full object-contain"
                />
                <canvas
                  ref={overlayCanvasRef}
                  className="absolute inset-0 pointer-events-none"
                />
              </>
            ) : (
              <div className="absolute inset-0 flex items-center justify-center">
                <div className="text-center">
                  <Camera className="h-16 w-16 text-slate-600 mx-auto mb-4" />
                  <p className="text-slate-400">اضغط لتشغيل الكاميرا</p>
                </div>
              </div>
            )}
          </div>
          <canvas ref={canvasRef} className="hidden" />
        </CardContent>
      </Card>

      {/* Motion Level Indicator */}
      {isStreaming && (
        <Card className="bg-slate-800/50 border-slate-700">
          <CardContent className="p-4">
            <div className="flex items-center justify-between">
              <span className="text-slate-400 text-sm">مستوى الحركة:</span>
              <Badge className={
                motionLevel === "مرتفع" ? "bg-red-500" :
                motionLevel === "متوسط" ? "bg-amber-500" :
                "bg-green-500"
              }>
                {motionLevel}
              </Badge>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Controls */}
      <div className="flex gap-3">
        {!isStreaming ? (
          <Button
            className="flex-1 bg-gradient-to-r from-emerald-600 to-teal-600"
            onClick={startWebcam}
            disabled={isLoadingModel}
          >
            <Camera className="h-5 w-5 ml-2" />
            تشغيل الكاميرا
          </Button>
        ) : (
          <>
            {!isAnalyzing ? (
              <Button
                className="flex-1 bg-gradient-to-r from-emerald-600 to-teal-600"
                onClick={startAnalysis}
                disabled={isLoadingModel}
              >
                <Play className="h-5 w-5 ml-2" />
                بدء التحليل
              </Button>
            ) : (
              <Button
                variant="outline"
                className="flex-1 border-amber-500 text-amber-500"
                onClick={stopAnalysis}
              >
                <Pause className="h-5 w-5 ml-2" />
                إيقاف مؤقت
              </Button>
            )}
            <Button
              variant="outline"
              className="border-red-500 text-red-500"
              onClick={stopWebcam}
            >
              <XCircle className="h-5 w-5" />
            </Button>
          </>
        )}
      </div>
    </div>
  );
}

// Results Panel
function ResultsPanel({ result, motionSummary }: { result: AnalysisResult | null; motionSummary: { hasSuspicious: boolean; count: number; level: string } }) {
  if (!result && !motionSummary.hasSuspicious) {
    return (
      <Card className="bg-slate-800/50 border-slate-700 h-full">
        <CardContent className="p-8 h-full flex items-center justify-center">
          <div className="text-center">
            <Shield className="h-16 w-16 text-slate-600 mx-auto mb-4" />
            <h3 className="text-lg font-medium text-white mb-2">لا يوجد تحليل بعد</h3>
            <p className="text-slate-400 text-sm">
              ابدأ التحليل لعرض النتائج
            </p>
          </div>
        </CardContent>
      </Card>
    );
  }

  const downloadResults = () => {
    const json = JSON.stringify({ result, motionSummary }, null, 2);
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "herz_analysis_result.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <ScrollArea className="h-[calc(100vh-200px)]">
      <div className="space-y-4 pl-4">
        {/* Status Card */}
        <Card className={`border-2 ${
          result?.isCrime 
            ? "bg-red-500/10 border-red-500/50" 
            : result?.isSuspicious || motionSummary.hasSuspicious
            ? "bg-amber-500/10 border-amber-500/50" 
            : "bg-green-500/10 border-green-500/50"
        }`}>
          <CardContent className="p-4">
            <div className="flex items-center gap-4">
              {result?.isCrime ? (
                <ShieldAlert className="h-10 w-10 text-red-500" />
              ) : result?.isSuspicious || motionSummary.hasSuspicious ? (
                <AlertTriangle className="h-10 w-10 text-amber-500" />
              ) : (
                <ShieldCheck className="h-10 w-10 text-green-500" />
              )}
              <div>
                <h3 className={`text-lg font-bold ${
                  result?.isCrime 
                    ? "text-red-400" 
                    : result?.isSuspicious || motionSummary.hasSuspicious
                    ? "text-amber-400" 
                    : "text-green-400"
                }`}>
                  {result?.isCrime 
                    ? `جريمة: ${result.crimeTypeAr}` 
                    : result?.isSuspicious || motionSummary.hasSuspicious
                    ? "سلوك مشبوه" 
                    : "لا يوجد تهديد"}
                </h3>
              </div>
            </div>
          </CardContent>
        </Card>

        {/* Motion Summary */}
        <Card className="bg-slate-800/50 border-slate-700">
          <CardHeader className="pb-2">
            <CardTitle className="text-white text-base flex items-center gap-2">
              <Activity className="h-4 w-4 text-emerald-400" />
              تحليل الحركة
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="p-3 bg-slate-700/30 rounded-lg">
              <span className="text-slate-400 text-xs block mb-1">مستوى الحركة:</span>
              <Badge className={
                motionSummary.level === "مرتفع" ? "bg-red-500" :
                motionSummary.level === "متوسط" ? "bg-amber-500" :
                "bg-green-500"
              }>
                {motionSummary.level}
              </Badge>
            </div>
            <div className="p-3 bg-slate-700/30 rounded-lg">
              <span className="text-slate-400 text-xs block mb-1">مناطق الحركة المشبوهة:</span>
              <p className="text-white font-bold">{motionSummary.count}</p>
            </div>
          </CardContent>
        </Card>

        {/* Detection Details */}
        {result && (
          <Card className="bg-slate-800/50 border-slate-700">
            <CardHeader className="pb-2">
              <CardTitle className="text-white text-base">تفاصيل الكشف</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3">
              <div className="p-3 bg-slate-700/30 rounded-lg">
                <span className="text-slate-400 text-xs block mb-1">نوع الجريمة:</span>
                <p className={`font-bold ${result.isCrime ? "text-red-400" : "text-green-400"}`}>
                  {result.crimeTypeAr}
                </p>
              </div>

              <div className="p-3 bg-slate-700/30 rounded-lg">
                <span className="text-slate-400 text-xs block mb-1">التصنيف المتوقع:</span>
                <p className="text-white font-medium text-sm">
                  {result.classificationAr}
                </p>
              </div>

              <div className="p-3 bg-slate-700/30 rounded-lg">
                <span className="text-slate-400 text-xs block mb-1">الوقت التقريبي لحدوث الجريمة:</span>
                <p className="text-white font-mono">
                  {result.timestamp}
                </p>
              </div>

              <div className="p-3 bg-slate-700/30 rounded-lg">
                <span className="text-slate-400 text-xs block mb-1">نسبة الثقة:</span>
                <div className="flex items-center gap-2 mt-1">
                  <Progress value={result.confidence * 100} className="h-2 flex-1" />
                  <span className="text-white font-medium text-sm">
                    {(result.confidence * 100).toFixed(1)}%
                  </span>
                </div>
              </div>
            </CardContent>
          </Card>
        )}

        {/* Time Segments */}
        {result?.timeSegments && result.timeSegments.length > 0 && (
          <Card className="bg-slate-800/50 border-slate-700">
            <CardHeader className="pb-2">
              <CardTitle className="text-white text-base flex items-center gap-2">
                <Clock className="h-4 w-4 text-emerald-400" />
                التقسيم الزمني
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="space-y-2">
                {result.timeSegments.map((segment, idx) => (
                  <div
                    key={idx}
                    className={`p-2 rounded-lg border ${
                      segment.type === "crime"
                        ? "bg-red-500/10 border-red-500/30"
                        : "bg-amber-500/10 border-amber-500/30"
                    }`}
                  >
                    <div className="flex items-center justify-between mb-1">
                      <Badge className={segment.type === "crime" ? "bg-red-500" : "bg-amber-500"} >
                        {segment.crimeTypeAr}
                      </Badge>
                      <span className="text-xs text-slate-400 font-mono">
                        {segment.start} - {segment.end}
                      </span>
                    </div>
                    <p className="text-xs text-slate-300">{segment.descriptionAr}</p>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>
        )}

        {/* Download Button */}
        <Button
          variant="outline"
          className="w-full border-slate-600 text-slate-300"
          onClick={downloadResults}
        >
          <Download className="h-4 w-4 ml-2" />
          تحميل النتائج
        </Button>
      </div>
    </ScrollArea>
  );
}

// Main Dashboard Page
export default function HerzDemo() {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [analysisMode, setAnalysisMode] = useState<"upload" | "webcam">("upload");
  const [analysisResult, setAnalysisResult] = useState<AnalysisResult | null>(null);
  const [motionSummary, setMotionSummary] = useState({
    hasSuspicious: false,
    count: 0,
    level: "منخفض",
  });
  const [stats, setStats] = useState({
    totalAnalyses: 0,
    crimesDetected: 0,
    suspiciousEvents: 0,
    motionAlerts: 0,
  });

  const handleAnalysisComplete = (result: AnalysisResult) => {
    setAnalysisResult(result);
    setStats(prev => ({
      ...prev,
      totalAnalyses: prev.totalAnalyses + 1,
      crimesDetected: prev.crimesDetected + (result.isCrime ? 1 : 0),
      suspiciousEvents: prev.suspiciousEvents + (result.isSuspicious ? 1 : 0),
    }));
  };

  const handleMotionDetected = (frame: MotionFrame) => {
    const summary = getMotionSummary(frame);
    setMotionSummary({
      hasSuspicious: summary.hasSuspiciousMotion,
      count: summary.suspiciousRegionCount,
      level: summary.overallMotionLevel,
    });
    
    if (summary.hasSuspiciousMotion) {
      setStats(prev => ({
        ...prev,
        motionAlerts: prev.motionAlerts + 1,
      }));
    }
  };

  const handleWebcamUpdate = (result: DetectionResult | null) => {
    if (result) {
      setAnalysisResult({
        isSuspicious: result.isSuspicious,
        isCrime: result.isCrime,
        crimeType: result.crimeType,
        crimeTypeAr: result.crimeTypeAr,
        classification: result.classification,
        classificationAr: result.classificationAr,
        confidence: result.confidence,
        timestamp: result.timestamp,
        caption: "",
        captionAr: result.isCrime 
          ? `تم اكتشاف ${result.crimeTypeAr}`
          : result.isSuspicious
          ? "تم رصد سلوك مشبوه"
          : "لا يوجد نشاط مشبوه",
        timeSegments: [],
        frameResults: [result],
        motionRegions: [],
      });
    }
  };

  const resetAnalysis = () => {
    setAnalysisResult(null);
    setMotionSummary({ hasSuspicious: false, count: 0, level: "منخفض" });
    resetMotionDetection();
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900" dir="rtl">
      {/* Sidebar */}
      <Sidebar activeTab={activeTab} onTabChange={setActiveTab} />

      {/* Main Content */}
      <div className="mr-20 lg:mr-64">
        {/* Header */}
        <header className="border-b border-slate-700 bg-slate-900/80 backdrop-blur-sm sticky top-0 z-30">
          <div className="px-6 py-4 flex items-center justify-between">
            <div>
              <h2 className="text-xl font-bold text-white">
                {activeTab === "dashboard" && "لوحة التحكم"}
                {activeTab === "analysis" && "تحليل الفيديو"}
                {activeTab === "alerts" && "التنبيهات"}
                {activeTab === "settings" && "الإعدادات"}
              </h2>
              <p className="text-sm text-slate-400">نظام حِرْز للتنبؤ بالسلوك وكشف الجرائم</p>
            </div>
            <Button
              variant="ghost"
              size="sm"
              className="text-slate-400 hover:text-white"
              onClick={resetAnalysis}
            >
              <RefreshCw className="h-4 w-4 ml-2" />
              إعادة تعيين
            </Button>
          </div>
        </header>

        {/* Dashboard Content */}
        {activeTab === "dashboard" && (
          <main className="p-6">
            {/* Stats Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 mb-6">
              <StatsCard
                title="إجمالي التحليلات"
                value={stats.totalAnalyses}
                icon={BarChart3}
                color="blue"
              />
              <StatsCard
                title="الجرائم المكتشفة"
                value={stats.crimesDetected}
                icon={ShieldAlert}
                color="red"
              />
              <StatsCard
                title="الأحداث المشبوهة"
                value={stats.suspiciousEvents}
                icon={AlertTriangle}
                color="amber"
              />
              <StatsCard
                title="تنبيهات الحركة"
                value={stats.motionAlerts}
                icon={Activity}
                color="emerald"
              />
            </div>

            {/* Main Analysis Area */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              {/* Analysis Panel */}
              <div className="lg:col-span-2">
                <Card className="bg-slate-800/50 border-slate-700">
                  <CardHeader>
                    <div className="flex items-center justify-between">
                      <CardTitle className="text-white flex items-center gap-2">
                        <Scan className="h-5 w-5 text-emerald-400" />
                        تحليل السلوك
                      </CardTitle>
                      <div className="flex gap-2">
                        <Button
                          size="sm"
                          variant={analysisMode === "upload" ? "default" : "outline"}
                          className={analysisMode === "upload" ? "bg-emerald-600" : "border-slate-600"}
                          onClick={() => setAnalysisMode("upload")}
                        >
                          <Upload className="h-4 w-4 ml-1" />
                          فيديو
                        </Button>
                        <Button
                          size="sm"
                          variant={analysisMode === "webcam" ? "default" : "outline"}
                          className={analysisMode === "webcam" ? "bg-emerald-600" : "border-slate-600"}
                          onClick={() => setAnalysisMode("webcam")}
                        >
                          <Camera className="h-4 w-4 ml-1" />
                          كاميرا
                        </Button>
                      </div>
                    </div>
                  </CardHeader>
                  <CardContent>
                    {analysisMode === "upload" ? (
                      <VideoAnalysisPanel
                        onAnalysisComplete={handleAnalysisComplete}
                        onMotionDetected={handleMotionDetected}
                      />
                    ) : (
                      <WebcamAnalysisPanel
                        onAnalysisUpdate={handleWebcamUpdate}
                        onMotionDetected={handleMotionDetected}
                      />
                    )}
                  </CardContent>
                </Card>
              </div>

              {/* Results Panel */}
              <div>
                <Card className="bg-slate-800/50 border-slate-700 h-full">
                  <CardHeader>
                    <CardTitle className="text-white flex items-center gap-2">
                      <Eye className="h-5 w-5 text-emerald-400" />
                      نتائج التحليل
                    </CardTitle>
                  </CardHeader>
                  <CardContent className="p-0">
                    <ResultsPanel result={analysisResult} motionSummary={motionSummary} />
                  </CardContent>
                </Card>
              </div>
            </div>
          </main>
        )}

        {/* Analysis Tab */}
        {activeTab === "analysis" && (
          <main className="p-6">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div>
                <Card className="bg-slate-800/50 border-slate-700">
                  <CardHeader>
                    <CardTitle className="text-white">تحليل متقدم</CardTitle>
                    <CardDescription className="text-slate-400">
                      تحليل مفصل للفيديو مع تتبع الحركة
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <VideoAnalysisPanel
                      onAnalysisComplete={handleAnalysisComplete}
                      onMotionDetected={handleMotionDetected}
                    />
                  </CardContent>
                </Card>
              </div>
              <div>
                <ResultsPanel result={analysisResult} motionSummary={motionSummary} />
              </div>
            </div>
          </main>
        )}

        {/* Alerts Tab */}
        {activeTab === "alerts" && (
          <main className="p-6">
            <Card className="bg-slate-800/50 border-slate-700">
              <CardHeader>
                <CardTitle className="text-white flex items-center gap-2">
                  <Bell className="h-5 w-5 text-emerald-400" />
                  سجل التنبيهات
                </CardTitle>
              </CardHeader>
              <CardContent>
                {stats.crimesDetected === 0 && stats.suspiciousEvents === 0 && stats.motionAlerts === 0 ? (
                  <div className="text-center py-12">
                    <Bell className="h-16 w-16 text-slate-600 mx-auto mb-4" />
                    <p className="text-slate-400">لا توجد تنبيهات حتى الآن</p>
                  </div>
                ) : (
                  <div className="space-y-3">
                    {analysisResult?.isCrime && (
                      <div className="p-4 bg-red-500/10 border border-red-500/30 rounded-lg">
                        <div className="flex items-center gap-3">
                          <ShieldAlert className="h-6 w-6 text-red-400" />
                          <div>
                            <p className="text-red-400 font-bold">جريمة مكتشفة: {analysisResult.crimeTypeAr}</p>
                            <p className="text-slate-400 text-sm">الوقت: {analysisResult.timestamp}</p>
                          </div>
                        </div>
                      </div>
                    )}
                    {(analysisResult?.isSuspicious && !analysisResult.isCrime) || motionSummary.hasSuspicious ? (
                      <div className="p-4 bg-amber-500/10 border border-amber-500/30 rounded-lg">
                        <div className="flex items-center gap-3">
                          <AlertTriangle className="h-6 w-6 text-amber-400" />
                          <div>
                            <p className="text-amber-400 font-bold">حركة مشبوهة</p>
                            <p className="text-slate-400 text-sm">مناطق مشبوهة: {motionSummary.count}</p>
                          </div>
                        </div>
                      </div>
                    ) : null}
                  </div>
                )}
              </CardContent>
            </Card>
          </main>
        )}

        {/* Settings Tab */}
        {activeTab === "settings" && (
          <main className="p-6">
            <Card className="bg-slate-800/50 border-slate-700">
              <CardHeader>
                <CardTitle className="text-white flex items-center gap-2">
                  <Settings className="h-5 w-5 text-emerald-400" />
                  الإعدادات
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="space-y-4">
                  <div className="p-4 bg-slate-700/30 rounded-lg">
                    <h4 className="text-white font-medium mb-2">نموذج الكشف</h4>
                    <p className="text-slate-400 text-sm">MobileNet v2 + Motion Detection</p>
                  </div>
                  <div className="p-4 bg-slate-700/30 rounded-lg">
                    <h4 className="text-white font-medium mb-2">حد الحركة المشبوهة</h4>
                    <p className="text-slate-400 text-sm">40% من شدة الحركة</p>
                  </div>
                  <div className="p-4 bg-slate-700/30 rounded-lg">
                    <h4 className="text-white font-medium mb-2">الإصدار</h4>
                    <p className="text-slate-400 text-sm">حِرْز v2.1 - تتبع الحركة</p>
                  </div>
                </div>
              </CardContent>
            </Card>
          </main>
        )}

        {/* Footer */}
        <footer className="border-t border-slate-700 mt-8">
          <div className="px-6 py-4">
            <p className="text-center text-sm text-slate-500">
              حِرْز - نظام متقدم للتنبؤ بالسلوك وكشف الجرائم
            </p>
          </div>
        </footer>
      </div>
    </div>
  );
}
