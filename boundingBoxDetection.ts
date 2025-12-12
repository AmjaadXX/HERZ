/**
 * حِرْز - Bounding Box Detection Service
 * Uses COCO-SSD for object detection with bounding boxes
 */

import * as tf from '@tensorflow/tfjs';
import * as cocoSsd from '@tensorflow-models/coco-ssd';

// Detection result interface
export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DetectedObject {
  class: string;
  classAr: string;
  score: number;
  bbox: BoundingBox;
  isSuspicious: boolean;
  suspicionReason?: string;
  suspicionReasonAr?: string;
}

// Class name translations
const CLASS_TRANSLATIONS: Record<string, string> = {
  'person': 'شخص',
  'bicycle': 'دراجة',
  'car': 'سيارة',
  'motorcycle': 'دراجة نارية',
  'airplane': 'طائرة',
  'bus': 'حافلة',
  'train': 'قطار',
  'truck': 'شاحنة',
  'boat': 'قارب',
  'traffic light': 'إشارة مرور',
  'fire hydrant': 'صنبور إطفاء',
  'stop sign': 'علامة توقف',
  'parking meter': 'عداد موقف',
  'bench': 'مقعد',
  'bird': 'طائر',
  'cat': 'قطة',
  'dog': 'كلب',
  'horse': 'حصان',
  'sheep': 'خروف',
  'cow': 'بقرة',
  'elephant': 'فيل',
  'bear': 'دب',
  'zebra': 'حمار وحشي',
  'giraffe': 'زرافة',
  'backpack': 'حقيبة ظهر',
  'umbrella': 'مظلة',
  'handbag': 'حقيبة يد',
  'tie': 'ربطة عنق',
  'suitcase': 'حقيبة سفر',
  'frisbee': 'قرص طائر',
  'skis': 'زلاجات',
  'snowboard': 'لوح تزلج',
  'sports ball': 'كرة رياضية',
  'kite': 'طائرة ورقية',
  'baseball bat': 'مضرب بيسبول',
  'baseball glove': 'قفاز بيسبول',
  'skateboard': 'لوح تزلج',
  'surfboard': 'لوح ركوب أمواج',
  'tennis racket': 'مضرب تنس',
  'bottle': 'زجاجة',
  'wine glass': 'كأس نبيذ',
  'cup': 'كوب',
  'fork': 'شوكة',
  'knife': 'سكين',
  'spoon': 'ملعقة',
  'bowl': 'وعاء',
  'banana': 'موز',
  'apple': 'تفاحة',
  'sandwich': 'شطيرة',
  'orange': 'برتقالة',
  'broccoli': 'بروكلي',
  'carrot': 'جزر',
  'hot dog': 'هوت دوج',
  'pizza': 'بيتزا',
  'donut': 'دونات',
  'cake': 'كعكة',
  'chair': 'كرسي',
  'couch': 'أريكة',
  'potted plant': 'نبات محفوظ',
  'bed': 'سرير',
  'dining table': 'طاولة طعام',
  'toilet': 'مرحاض',
  'tv': 'تلفزيون',
  'laptop': 'حاسوب محمول',
  'mouse': 'فأرة',
  'remote': 'جهاز تحكم',
  'keyboard': 'لوحة مفاتيح',
  'cell phone': 'هاتف محمول',
  'microwave': 'ميكروويف',
  'oven': 'فرن',
  'toaster': 'محمصة',
  'sink': 'حوض',
  'refrigerator': 'ثلاجة',
  'book': 'كتاب',
  'clock': 'ساعة',
  'vase': 'مزهرية',
  'scissors': 'مقص',
  'teddy bear': 'دمية دب',
  'hair drier': 'مجفف شعر',
  'toothbrush': 'فرشاة أسنان',
};

// Suspicious object classes
const SUSPICIOUS_OBJECTS = new Set([
  'knife',
  'scissors',
  'baseball bat',
  'bottle',
  'backpack',
  'suitcase',
  'handbag',
]);

// Potentially dangerous combinations
const DANGEROUS_COMBINATIONS = [
  { objects: ['person', 'knife'], reason: 'Person with knife detected', reasonAr: 'شخص يحمل سكين' },
  { objects: ['person', 'baseball bat'], reason: 'Person with bat detected', reasonAr: 'شخص يحمل مضرب' },
  { objects: ['person', 'scissors'], reason: 'Person with scissors detected', reasonAr: 'شخص يحمل مقص' },
];

// Model instance
let model: cocoSsd.ObjectDetection | null = null;
let isLoading = false;

/**
 * Load the COCO-SSD model
 */
export async function loadDetectionModel(): Promise<boolean> {
  if (model) return true;
  if (isLoading) {
    while (isLoading) {
      await new Promise(resolve => setTimeout(resolve, 100));
    }
    return model !== null;
  }
  
  isLoading = true;
  try {
    await tf.setBackend('webgl');
    await tf.ready();
    
    model = await cocoSsd.load({
      base: 'lite_mobilenet_v2',
    });
    
    console.log('حِرْز: Detection model loaded successfully');
    isLoading = false;
    return true;
  } catch (error) {
    console.error('حِرْز: Failed to load detection model:', error);
    isLoading = false;
    return false;
  }
}

/**
 * Check if model is loaded
 */
export function isDetectionModelLoaded(): boolean {
  return model !== null;
}

/**
 * Detect objects in an image/video frame
 */
export async function detectObjects(
  imageElement: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
  minScore: number = 0.5
): Promise<DetectedObject[]> {
  if (!model) {
    await loadDetectionModel();
  }
  
  if (!model) {
    throw new Error('Detection model not loaded');
  }
  
  try {
    const predictions = await model.detect(imageElement, 20, minScore);
    
    const detectedObjects: DetectedObject[] = predictions.map(pred => {
      const isSuspicious = SUSPICIOUS_OBJECTS.has(pred.class);
      
      return {
        class: pred.class,
        classAr: CLASS_TRANSLATIONS[pred.class] || pred.class,
        score: pred.score,
        bbox: {
          x: pred.bbox[0],
          y: pred.bbox[1],
          width: pred.bbox[2],
          height: pred.bbox[3],
        },
        isSuspicious,
        suspicionReason: isSuspicious ? `Suspicious object: ${pred.class}` : undefined,
        suspicionReasonAr: isSuspicious ? `كائن مشبوه: ${CLASS_TRANSLATIONS[pred.class] || pred.class}` : undefined,
      };
    });
    
    // Check for dangerous combinations
    const detectedClasses = new Set(detectedObjects.map(obj => obj.class));
    
    for (const combo of DANGEROUS_COMBINATIONS) {
      if (combo.objects.every(obj => detectedClasses.has(obj))) {
        // Mark relevant objects as suspicious
        detectedObjects.forEach(obj => {
          if (combo.objects.includes(obj.class)) {
            obj.isSuspicious = true;
            obj.suspicionReason = combo.reason;
            obj.suspicionReasonAr = combo.reasonAr;
          }
        });
      }
    }
    
    return detectedObjects;
  } catch (error) {
    console.error('حِرْز: Detection error:', error);
    throw error;
  }
}

/**
 * Draw bounding boxes on a canvas
 */
export function drawBoundingBoxes(
  ctx: CanvasRenderingContext2D,
  objects: DetectedObject[],
  scale: { x: number; y: number } = { x: 1, y: 1 }
): void {
  objects.forEach(obj => {
    const { x, y, width, height } = obj.bbox;
    const scaledX = x * scale.x;
    const scaledY = y * scale.y;
    const scaledWidth = width * scale.x;
    const scaledHeight = height * scale.y;
    
    // Set colors based on suspicion level
    if (obj.isSuspicious) {
      ctx.strokeStyle = '#ef4444'; // Red for suspicious
      ctx.fillStyle = 'rgba(239, 68, 68, 0.2)';
    } else {
      ctx.strokeStyle = '#22c55e'; // Green for normal
      ctx.fillStyle = 'rgba(34, 197, 94, 0.1)';
    }
    
    ctx.lineWidth = 3;
    
    // Draw filled rectangle
    ctx.fillRect(scaledX, scaledY, scaledWidth, scaledHeight);
    
    // Draw border
    ctx.strokeRect(scaledX, scaledY, scaledWidth, scaledHeight);
    
    // Draw label background
    const label = `${obj.classAr} (${(obj.score * 100).toFixed(0)}%)`;
    ctx.font = 'bold 14px Arial';
    const textMetrics = ctx.measureText(label);
    const textHeight = 20;
    const padding = 4;
    
    ctx.fillStyle = obj.isSuspicious ? '#ef4444' : '#22c55e';
    ctx.fillRect(
      scaledX,
      scaledY - textHeight - padding,
      textMetrics.width + padding * 2,
      textHeight + padding
    );
    
    // Draw label text
    ctx.fillStyle = '#ffffff';
    ctx.textBaseline = 'bottom';
    ctx.fillText(label, scaledX + padding, scaledY - padding);
    
    // Draw suspicion warning if applicable
    if (obj.isSuspicious && obj.suspicionReasonAr) {
      ctx.fillStyle = 'rgba(239, 68, 68, 0.9)';
      const warningText = `⚠️ ${obj.suspicionReasonAr}`;
      const warningMetrics = ctx.measureText(warningText);
      
      ctx.fillRect(
        scaledX,
        scaledY + scaledHeight,
        warningMetrics.width + padding * 2,
        textHeight + padding
      );
      
      ctx.fillStyle = '#ffffff';
      ctx.textBaseline = 'top';
      ctx.fillText(warningText, scaledX + padding, scaledY + scaledHeight + padding);
    }
  });
}

/**
 * Get summary of detected objects
 */
export function getDetectionSummary(objects: DetectedObject[]): {
  totalObjects: number;
  suspiciousCount: number;
  personCount: number;
  hasSuspiciousActivity: boolean;
  suspicionReasons: string[];
  suspicionReasonsAr: string[];
} {
  const suspiciousObjects = objects.filter(obj => obj.isSuspicious);
  const personCount = objects.filter(obj => obj.class === 'person').length;
  
  const suspicionReasons = Array.from(new Set(suspiciousObjects.map(obj => obj.suspicionReason).filter((r): r is string => Boolean(r))));
  const suspicionReasonsAr = Array.from(new Set(suspiciousObjects.map(obj => obj.suspicionReasonAr).filter((r): r is string => Boolean(r))));
  
  return {
    totalObjects: objects.length,
    suspiciousCount: suspiciousObjects.length,
    personCount,
    hasSuspiciousActivity: suspiciousObjects.length > 0,
    suspicionReasons,
    suspicionReasonsAr,
  };
}

/**
 * Cleanup model resources
 */
export function disposeDetectionModel(): void {
  if (model) {
    model = null;
  }
}
