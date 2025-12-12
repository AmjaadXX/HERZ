/**
 * حِرْز - Motion Detection Service
 * Tracks movement and predicts suspicious motion patterns
 */

export interface MotionRegion {
  x: number;
  y: number;
  width: number;
  height: number;
  intensity: number; // 0-1 motion intensity
  isSuspicious: boolean;
  velocity: { x: number; y: number };
}

export interface MotionFrame {
  regions: MotionRegion[];
  overallMotion: number;
  timestamp: number;
}

// Previous frame data for comparison
let previousFrameData: ImageData | null = null;
let previousRegions: MotionRegion[] = [];
let frameCount = 0;

// Motion detection settings
const GRID_SIZE = 16; // Divide frame into 16x16 grid cells
const MOTION_THRESHOLD = 25; // Pixel difference threshold
const SUSPICIOUS_THRESHOLD = 0.4; // Motion intensity for suspicious
const SMOOTHING_FACTOR = 0.3; // For smooth box transitions

/**
 * Reset motion detection state
 */
export function resetMotionDetection(): void {
  previousFrameData = null;
  previousRegions = [];
  frameCount = 0;
}

/**
 * Calculate pixel difference between two values
 */
function pixelDiff(a: number, b: number): number {
  return Math.abs(a - b);
}

/**
 * Detect motion between current and previous frame
 */
export function detectMotion(
  canvas: HTMLCanvasElement,
  ctx: CanvasRenderingContext2D
): MotionFrame {
  const width = canvas.width;
  const height = canvas.height;
  
  // Get current frame data
  const currentFrameData = ctx.getImageData(0, 0, width, height);
  const currentData = currentFrameData.data;
  
  frameCount++;
  
  // If no previous frame, store current and return empty
  if (!previousFrameData) {
    previousFrameData = currentFrameData;
    return {
      regions: [],
      overallMotion: 0,
      timestamp: Date.now(),
    };
  }
  
  const previousData = previousFrameData.data;
  
  // Calculate grid cell size
  const cellWidth = Math.floor(width / GRID_SIZE);
  const cellHeight = Math.floor(height / GRID_SIZE);
  
  // Motion accumulator for each grid cell
  const motionGrid: number[][] = [];
  for (let gy = 0; gy < GRID_SIZE; gy++) {
    motionGrid[gy] = [];
    for (let gx = 0; gx < GRID_SIZE; gx++) {
      motionGrid[gy][gx] = 0;
    }
  }
  
  // Calculate motion for each pixel and accumulate in grid
  let totalMotion = 0;
  let pixelCount = 0;
  
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      
      // Calculate grayscale difference
      const currentGray = (currentData[idx] + currentData[idx + 1] + currentData[idx + 2]) / 3;
      const previousGray = (previousData[idx] + previousData[idx + 1] + previousData[idx + 2]) / 3;
      const diff = pixelDiff(currentGray, previousGray);
      
      if (diff > MOTION_THRESHOLD) {
        const gx = Math.min(Math.floor(x / cellWidth), GRID_SIZE - 1);
        const gy = Math.min(Math.floor(y / cellHeight), GRID_SIZE - 1);
        motionGrid[gy][gx] += diff;
        totalMotion += diff;
        pixelCount++;
      }
    }
  }
  
  // Normalize motion values
  const maxCellMotion = cellWidth * cellHeight * 255;
  for (let gy = 0; gy < GRID_SIZE; gy++) {
    for (let gx = 0; gx < GRID_SIZE; gx++) {
      motionGrid[gy][gx] = Math.min(motionGrid[gy][gx] / maxCellMotion, 1);
    }
  }
  
  // Find motion regions (connected components with high motion)
  const regions: MotionRegion[] = [];
  const visited: boolean[][] = [];
  for (let gy = 0; gy < GRID_SIZE; gy++) {
    visited[gy] = [];
    for (let gx = 0; gx < GRID_SIZE; gx++) {
      visited[gy][gx] = false;
    }
  }
  
  // Flood fill to find connected motion regions
  function floodFill(startX: number, startY: number): MotionRegion | null {
    if (motionGrid[startY][startX] < 0.05) return null;
    
    const stack: Array<{ x: number; y: number }> = [{ x: startX, y: startY }];
    let minX = startX, maxX = startX, minY = startY, maxY = startY;
    let totalIntensity = 0;
    let cellCount = 0;
    
    while (stack.length > 0) {
      const { x, y } = stack.pop()!;
      
      if (x < 0 || x >= GRID_SIZE || y < 0 || y >= GRID_SIZE) continue;
      if (visited[y][x]) continue;
      if (motionGrid[y][x] < 0.03) continue;
      
      visited[y][x] = true;
      minX = Math.min(minX, x);
      maxX = Math.max(maxX, x);
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
      totalIntensity += motionGrid[y][x];
      cellCount++;
      
      // Add neighbors
      stack.push({ x: x - 1, y });
      stack.push({ x: x + 1, y });
      stack.push({ x, y: y - 1 });
      stack.push({ x, y: y + 1 });
    }
    
    if (cellCount < 2) return null; // Ignore very small regions
    
    const avgIntensity = totalIntensity / cellCount;
    
    return {
      x: minX * cellWidth,
      y: minY * cellHeight,
      width: (maxX - minX + 1) * cellWidth,
      height: (maxY - minY + 1) * cellHeight,
      intensity: avgIntensity,
      isSuspicious: avgIntensity > SUSPICIOUS_THRESHOLD,
      velocity: { x: 0, y: 0 },
    };
  }
  
  // Find all motion regions
  for (let gy = 0; gy < GRID_SIZE; gy++) {
    for (let gx = 0; gx < GRID_SIZE; gx++) {
      if (!visited[gy][gx] && motionGrid[gy][gx] > 0.05) {
        const region = floodFill(gx, gy);
        if (region) {
          regions.push(region);
        }
      }
    }
  }
  
  // Calculate velocity by comparing with previous regions
  if (previousRegions.length > 0) {
    for (const region of regions) {
      // Find closest previous region
      let closestDist = Infinity;
      let closestRegion: MotionRegion | null = null;
      
      for (const prevRegion of previousRegions) {
        const dx = (region.x + region.width / 2) - (prevRegion.x + prevRegion.width / 2);
        const dy = (region.y + region.height / 2) - (prevRegion.y + prevRegion.height / 2);
        const dist = Math.sqrt(dx * dx + dy * dy);
        
        if (dist < closestDist && dist < Math.max(region.width, region.height) * 2) {
          closestDist = dist;
          closestRegion = prevRegion;
        }
      }
      
      if (closestRegion) {
        region.velocity = {
          x: (region.x + region.width / 2) - (closestRegion.x + closestRegion.width / 2),
          y: (region.y + region.height / 2) - (closestRegion.y + closestRegion.height / 2),
        };
        
        // High velocity motion is more suspicious
        const speed = Math.sqrt(region.velocity.x ** 2 + region.velocity.y ** 2);
        if (speed > 20) {
          region.isSuspicious = true;
        }
      }
    }
  }
  
  // Smooth transitions with previous regions
  const smoothedRegions = smoothRegions(regions, previousRegions);
  
  // Store for next frame
  previousFrameData = currentFrameData;
  previousRegions = smoothedRegions;
  
  const overallMotion = pixelCount > 0 ? totalMotion / (pixelCount * 255) : 0;
  
  return {
    regions: smoothedRegions,
    overallMotion: Math.min(overallMotion, 1),
    timestamp: Date.now(),
  };
}

/**
 * Smooth region transitions between frames
 */
function smoothRegions(current: MotionRegion[], previous: MotionRegion[]): MotionRegion[] {
  if (previous.length === 0) return current;
  if (current.length === 0) {
    // Fade out previous regions
    return previous
      .map(r => ({
        ...r,
        intensity: r.intensity * 0.7,
      }))
      .filter(r => r.intensity > 0.1);
  }
  
  const smoothed: MotionRegion[] = [];
  
  for (const region of current) {
    // Find matching previous region
    let bestMatch: MotionRegion | null = null;
    let bestScore = 0;
    
    for (const prev of previous) {
      const overlapX = Math.max(0, 
        Math.min(region.x + region.width, prev.x + prev.width) - 
        Math.max(region.x, prev.x)
      );
      const overlapY = Math.max(0,
        Math.min(region.y + region.height, prev.y + prev.height) -
        Math.max(region.y, prev.y)
      );
      const overlapArea = overlapX * overlapY;
      const unionArea = region.width * region.height + prev.width * prev.height - overlapArea;
      const iou = unionArea > 0 ? overlapArea / unionArea : 0;
      
      if (iou > bestScore) {
        bestScore = iou;
        bestMatch = prev;
      }
    }
    
    if (bestMatch && bestScore > 0.2) {
      // Smooth transition
      smoothed.push({
        x: region.x * (1 - SMOOTHING_FACTOR) + bestMatch.x * SMOOTHING_FACTOR,
        y: region.y * (1 - SMOOTHING_FACTOR) + bestMatch.y * SMOOTHING_FACTOR,
        width: region.width * (1 - SMOOTHING_FACTOR) + bestMatch.width * SMOOTHING_FACTOR,
        height: region.height * (1 - SMOOTHING_FACTOR) + bestMatch.height * SMOOTHING_FACTOR,
        intensity: region.intensity,
        isSuspicious: region.isSuspicious,
        velocity: region.velocity,
      });
    } else {
      smoothed.push(region);
    }
  }
  
  return smoothed;
}

/**
 * Draw motion bounding boxes without labels
 */
export function drawMotionBoxes(
  ctx: CanvasRenderingContext2D,
  regions: MotionRegion[],
  scale: { x: number; y: number } = { x: 1, y: 1 }
): void {
  for (const region of regions) {
    const x = region.x * scale.x;
    const y = region.y * scale.y;
    const width = region.width * scale.x;
    const height = region.height * scale.y;
    
    // Color based on suspicion level and intensity
    const alpha = Math.min(0.3 + region.intensity * 0.5, 0.8);
    
    if (region.isSuspicious) {
      // Red for suspicious motion
      ctx.strokeStyle = `rgba(239, 68, 68, ${alpha})`;
      ctx.fillStyle = `rgba(239, 68, 68, ${alpha * 0.3})`;
      ctx.lineWidth = 3;
    } else {
      // Green/teal for normal motion
      ctx.strokeStyle = `rgba(20, 184, 166, ${alpha})`;
      ctx.fillStyle = `rgba(20, 184, 166, ${alpha * 0.2})`;
      ctx.lineWidth = 2;
    }
    
    // Draw rounded rectangle
    const radius = 8;
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.lineTo(x + width - radius, y);
    ctx.quadraticCurveTo(x + width, y, x + width, y + radius);
    ctx.lineTo(x + width, y + height - radius);
    ctx.quadraticCurveTo(x + width, y + height, x + width - radius, y + height);
    ctx.lineTo(x + radius, y + height);
    ctx.quadraticCurveTo(x, y + height, x, y + height - radius);
    ctx.lineTo(x, y + radius);
    ctx.quadraticCurveTo(x, y, x + radius, y);
    ctx.closePath();
    
    ctx.fill();
    ctx.stroke();
    
    // Draw motion direction indicator for suspicious regions
    if (region.isSuspicious && (Math.abs(region.velocity.x) > 5 || Math.abs(region.velocity.y) > 5)) {
      const centerX = x + width / 2;
      const centerY = y + height / 2;
      const arrowLength = Math.min(30, Math.sqrt(region.velocity.x ** 2 + region.velocity.y ** 2));
      const angle = Math.atan2(region.velocity.y, region.velocity.x);
      
      ctx.strokeStyle = `rgba(239, 68, 68, ${alpha + 0.2})`;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(centerX, centerY);
      ctx.lineTo(
        centerX + Math.cos(angle) * arrowLength * scale.x,
        centerY + Math.sin(angle) * arrowLength * scale.y
      );
      ctx.stroke();
      
      // Arrow head
      const headLength = 8;
      ctx.beginPath();
      ctx.moveTo(
        centerX + Math.cos(angle) * arrowLength * scale.x,
        centerY + Math.sin(angle) * arrowLength * scale.y
      );
      ctx.lineTo(
        centerX + Math.cos(angle) * arrowLength * scale.x - Math.cos(angle - Math.PI / 6) * headLength,
        centerY + Math.sin(angle) * arrowLength * scale.y - Math.sin(angle - Math.PI / 6) * headLength
      );
      ctx.moveTo(
        centerX + Math.cos(angle) * arrowLength * scale.x,
        centerY + Math.sin(angle) * arrowLength * scale.y
      );
      ctx.lineTo(
        centerX + Math.cos(angle) * arrowLength * scale.x - Math.cos(angle + Math.PI / 6) * headLength,
        centerY + Math.sin(angle) * arrowLength * scale.y - Math.sin(angle + Math.PI / 6) * headLength
      );
      ctx.stroke();
    }
    
    // Pulsing effect for suspicious regions
    if (region.isSuspicious) {
      const pulseAlpha = (Math.sin(Date.now() / 200) + 1) / 2 * 0.3;
      ctx.strokeStyle = `rgba(239, 68, 68, ${pulseAlpha})`;
      ctx.lineWidth = 6;
      ctx.stroke();
    }
  }
}

/**
 * Get motion analysis summary
 */
export function getMotionSummary(frame: MotionFrame): {
  hasSuspiciousMotion: boolean;
  suspiciousRegionCount: number;
  totalRegionCount: number;
  overallMotionLevel: string;
  maxIntensity: number;
} {
  const suspiciousRegions = frame.regions.filter(r => r.isSuspicious);
  const maxIntensity = frame.regions.length > 0 
    ? Math.max(...frame.regions.map(r => r.intensity))
    : 0;
  
  let overallMotionLevel = "منخفض";
  if (frame.overallMotion > 0.3) overallMotionLevel = "مرتفع";
  else if (frame.overallMotion > 0.15) overallMotionLevel = "متوسط";
  
  return {
    hasSuspiciousMotion: suspiciousRegions.length > 0,
    suspiciousRegionCount: suspiciousRegions.length,
    totalRegionCount: frame.regions.length,
    overallMotionLevel,
    maxIntensity,
  };
}
