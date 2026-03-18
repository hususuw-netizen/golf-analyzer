import {
    PoseLandmarker,
    FilesetResolver,
    DrawingUtils
} from "https://cdn.skypack.dev/@mediapipe/tasks-vision@0.10.3";

const videoElement = document.getElementById("swing-video");
const canvasElement = document.getElementById("output-canvas");
const canvasCtx = canvasElement.getContext("2d");
const fileInput = document.getElementById("video-upload");
const uploadBtn = document.querySelector(".upload-button");
const loadingText = document.getElementById("loading-text");
const loadingIndicator = document.getElementById("loading");
const videoContainer = document.getElementById("video-container");

// AI Diagnostic UI elements
const controlsPanel = document.getElementById("controls");
const reanalyzeBtn = document.getElementById("reanalyze-btn");
const aiDiagnoseBtn = document.getElementById("ai-diagnose-btn");

const aiReportPanel = document.getElementById("ai-report-panel");
const aiScore = document.getElementById("ai-score");
const aiReportContent = document.getElementById("ai-report-content");

let poseLandmarker = null;
let runningMode = "VIDEO";
let lastVideoTime = -1;
let detectionLoopId = null;
let isAnalyzing = false;

const poseState = {
    landmarksHistory: [],
    history60: [], // Store the last 60 frames for AI
    prevSmoothedLandmarks: null,
    frameCounter: 0,
    clubTrails: []
};

function drawGolfSkeleton(canvasCtx, landmarks, canvasElement) {
    const { width, height } = canvasElement;
    
    // 1. 高爾夫專用骨架線配置 (分為四肢與軀幹)
    const LIMB_LINES = [
        [11,13],[13,15],[15,17],      // 左臂：肩→肘→腕→掌
        [12,14],[14,16],[16,18],      // 右臂：肩→肘→腕→掌
        [23,25],[25,27],[27,29],      // 左腿：髖→膝→踝→腳跟
        [24,26],[26,28],[28,30]       // 右腿：髖→膝→踝→腳跟
    ];

    const TORSO_LINES = [
        [11,12],                      // 肩線
        [23,24],                      // 髖線
        [11,23],[12,24],              // 肩到髖
        [8,11],[8,12]                 // 骨盆到肩
    ];

    // 2. 高爾夫專用關節點配置
    const GOLF_KEYPOINTS = [8,11,12,13,14,15,16,17,18,23,24,25,26,27,28,29,30];

    // --- 開始繪製 ---
    
    // A. 繪製軀幹虛線 (細淡虛線)
    canvasCtx.strokeStyle = '#66FFAA'; // 淡綠色
    canvasCtx.lineWidth = 3;
    canvasCtx.setLineDash([10, 5]); // 虛線模式
    canvasCtx.lineCap = 'round';
    canvasCtx.lineJoin = 'round';

    TORSO_LINES.forEach(([a, b]) => {
        const lmA = landmarks[a];
        const lmB = landmarks[b];
        if (lmA && lmB && lmA.visibility >= 0.2 && lmB.visibility >= 0.2) {
            canvasCtx.beginPath();
            canvasCtx.moveTo(lmA.x * width, lmA.y * height);
            canvasCtx.lineTo(lmB.x * width, lmB.y * height);
            canvasCtx.stroke();
        }
    });

    // 恢復實線模式
    canvasCtx.setLineDash([]);

    // B. 繪製四肢實線 (粗亮實線)
    canvasCtx.strokeStyle = '#00FF66'; // 全實心亮綠色
    canvasCtx.lineWidth = 8;
    canvasCtx.lineCap = 'round';
    canvasCtx.lineJoin = 'round';

    LIMB_LINES.forEach(([a, b]) => {
        const lmA = landmarks[a];
        const lmB = landmarks[b];
        if (lmA && lmB && lmA.visibility >= 0.2 && lmB.visibility >= 0.2) {
            canvasCtx.beginPath();
            canvasCtx.moveTo(lmA.x * width, lmA.y * height);
            canvasCtx.lineTo(lmB.x * width, lmB.y * height);
            canvasCtx.stroke();
        }
    });

    // C. 繪製關節點 (白紅雙色圓點＋數字)
    canvasCtx.textAlign = 'center';
    canvasCtx.textBaseline = 'middle';
    canvasCtx.font = 'bold 10px Arial';

    GOLF_KEYPOINTS.forEach(index => {
        const lm = landmarks[index];
        if (lm && lm.visibility >= 0.2) {
            const x = lm.x * width;
            const y = lm.y * height;
            
            // 半徑 8px
            const r = 8; 
            
            canvasCtx.beginPath();
            canvasCtx.arc(x, y, r, 0, 2 * Math.PI);
            
            // 實心圓 (純白)
            canvasCtx.fillStyle = '#FFFFFF';
            canvasCtx.fill();
            
            // 外框 (純紅, lineWidth: 2)
            canvasCtx.lineWidth = 2;
            canvasCtx.strokeStyle = '#FF0000';
            canvasCtx.stroke();

            // 數字標籤 (純紅)
            canvasCtx.fillStyle = '#FF0000';
            canvasCtx.fillText(index.toString(), x, y);
        }
    });

}

// Initialize MediaPipe Pose Landmarker
async function initializePoseLandmarker() {
    try {
        const vision = await FilesetResolver.forVisionTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
        );
        poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`,
                delegate: "GPU"
            },
            runningMode: runningMode,
            numPoses: 1
        });
        
        // Hide loader once ready
        loadingIndicator.style.display = "none";
        console.log("PoseLandmarker loaded successfully.");
    } catch (error) {
        console.error("Error loading MediaPipe PoseLandmarker:", error);
        loadingText.innerText = "載入模型失敗，請確認網路連線。";
        loadingIndicator.querySelector('.loader').style.display = "none";
    }
}

// Ensure the canvas resolution matches the video resolution
function updateCanvasSize() {
    canvasElement.width = videoElement.videoWidth;
    canvasElement.height = videoElement.videoHeight;
}

// Process the video frames continuously while playing
async function renderLoop() {
    if (videoElement.paused || videoElement.ended) {
        cancelAnimationFrame(detectionLoopId);
        return;
    }

    if (poseLandmarker && videoElement.currentTime !== lastVideoTime) {
        lastVideoTime = videoElement.currentTime;

        // Ensure canvas size is correct (sometimes video dimensions aren't immediately available)
        if (canvasElement.width !== videoElement.videoWidth) {
            updateCanvasSize();
        }

        const startTimeMs = performance.now();
        
        try {
            // Detect pose on the current video frame
            const poseLandmarkerResult = poseLandmarker.detectForVideo(videoElement, startTimeMs);
            
            // Clear previous canvas
            canvasCtx.save();
            canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
            
            // Draw new results
            if (poseLandmarkerResult.landmarks && poseLandmarkerResult.landmarks.length > 0) {
                // Fixed 5 frames smoothing
                const landmarks = poseLandmarkerResult.landmarks[0];
                poseState.landmarksHistory.push(landmarks);
                if (poseState.landmarksHistory.length > 5) poseState.landmarksHistory.shift();

                const smoothed = landmarks.map((lm, i) => {
                    if (poseState.landmarksHistory.length === 1) return lm;
                    const avg = poseState.landmarksHistory.reduce((sum, hist) => ({
                        x: sum.x + hist[i].x, y: sum.y + hist[i].y,
                        z: sum.z + hist[i].z, v: sum.v + (hist[i].visibility || 0)
                    }), { x: 0, y: 0, z: 0, v: 0 });
                    const n = poseState.landmarksHistory.length;
                    return { x: avg.x / n, y: avg.y / n, z: avg.z / n, visibility: Math.max(0.2, avg.v / n) };
                });

                const smoothedLandmarks = smoothed;
                poseState.prevSmoothedLandmarks = smoothedLandmarks;

                poseState.history60.push(smoothedLandmarks);
                if (poseState.history60.length > 60) {
                    poseState.history60.shift();
                }

                // 使用新的專屬繪圖函式畫骨架
                drawGolfSkeleton(canvasCtx, smoothedLandmarks, canvasElement);

                console.log('檢查變數：', smoothedLandmarks?.[15], smoothedLandmarks?.[16]);
                canvasCtx.strokeStyle = '#FF9500';
                canvasCtx.lineWidth = 6;
                if (smoothedLandmarks && smoothedLandmarks[15] && smoothedLandmarks[16]) {
                    canvasCtx.beginPath();
                    canvasCtx.moveTo(smoothedLandmarks[15].x * canvasElement.width, smoothedLandmarks[15].y * canvasElement.height);
                    canvasCtx.lineTo(smoothedLandmarks[16].x * canvasElement.width, smoothedLandmarks[16].y * canvasElement.height);
                    canvasCtx.stroke();
                    console.log('✅ 橘色球桿線已畫');
                }
            }
            canvasCtx.restore();
        } catch (error) {
            console.error("Detection error:", error);
        }
    }

    // Call renderLoop again for the next frame
    detectionLoopId = requestAnimationFrame(renderLoop);
}

// Event Listeners
fileInput.addEventListener("change", (event) => {
    const file = event.target.files[0];
    if (!file) return;

    if (!poseLandmarker) {
        alert("模型仍在載入中，請稍候再試。");
        return;
    }

    // Show video container
    videoContainer.style.display = "flex";
    
    // Clear old blob URL if any
    if (videoElement.src) {
        URL.revokeObjectURL(videoElement.src);
    }
    
    // Create new blob URL for the uploaded local file
    const objectURL = URL.createObjectURL(file);
    videoElement.src = objectURL;
    
    // Reset state
    lastVideoTime = -1;
    poseState.landmarksHistory = [];
    poseState.history60 = [];
    poseState.prevSmoothedLandmarks = null;
    poseState.clubTrails = [];
    poseState.frameCounter = 0;
    
    // Hide UI
    if(aiReportPanel) aiReportPanel.style.display = 'none';
    if(controlsPanel) controlsPanel.style.display = 'flex';
    canvasElement.classList.remove('ai-analyzing');
    if(aiDiagnoseBtn) aiDiagnoseBtn.innerHTML = '🤖 AI診斷';
    
    if (detectionLoopId) {
        cancelAnimationFrame(detectionLoopId);
    }
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);

    // Once video metadata is loaded (dimensions, etc)
    videoElement.addEventListener('loadedmetadata', () => {
        updateCanvasSize();
    }, { once: true });
});

// Start detection loop when video plays
videoElement.addEventListener("play", () => {
    // MediaPipe requires the video to be actually rendering to process frames properly sometimes
    // But since it's local URL it should be fast.
    detectionLoopId = requestAnimationFrame(renderLoop);
});

// Pause detection loop when user pauses
videoElement.addEventListener("pause", () => {
    if (detectionLoopId) {
        cancelAnimationFrame(detectionLoopId);
    }
});

// Restart detection loop when the user seeks through the video (drags the timeline)
videoElement.addEventListener("seeked", async () => {
    poseState.clubTrails = []; // 清空軌跡緩衝，避免出現誇張的跳躍連線
    if (!poseLandmarker || videoElement.paused) return;
    
    // A single frame process to update the skeleton when scrubbing the timeline
    if (videoElement.currentTime !== lastVideoTime) {
        lastVideoTime = videoElement.currentTime;
        const startTimeMs = performance.now();
        const poseLandmarkerResult = poseLandmarker.detectForVideo(videoElement, startTimeMs);
        
        canvasCtx.save();
        canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);
        
        if (poseLandmarkerResult.landmarks && poseLandmarkerResult.landmarks.length > 0) {
            const landmarks = poseLandmarkerResult.landmarks[0];
            const smoothedLandmarks = landmarks;

            drawGolfSkeleton(canvasCtx, smoothedLandmarks, canvasElement);

            console.log('檢查變數：', smoothedLandmarks?.[15], smoothedLandmarks?.[16]);
            canvasCtx.strokeStyle = '#FF9500';
            canvasCtx.lineWidth = 6;
            if (smoothedLandmarks && smoothedLandmarks[15] && smoothedLandmarks[16]) {
                canvasCtx.beginPath();
                canvasCtx.moveTo(smoothedLandmarks[15].x * canvasElement.width, smoothedLandmarks[15].y * canvasElement.height);
                canvasCtx.lineTo(smoothedLandmarks[16].x * canvasElement.width, smoothedLandmarks[16].y * canvasElement.height);
                canvasCtx.stroke();
                console.log('✅ 橘色球桿線已畫');
            }
        }
        canvasCtx.restore();
    }
});

// Initialize on page load
initializePoseLandmarker();

// --- AI Diagnostic Logic ---
function getAngle2D(p1, p2, p3) {
    if(!p1 || !p2 || !p3) return 0;
    const a = Math.pow(p3.x - p1.x, 2) + Math.pow(p3.y - p1.y, 2);
    const b = Math.pow(p3.x - p2.x, 2) + Math.pow(p3.y - p2.y, 2);
    const c = Math.pow(p1.x - p2.x, 2) + Math.pow(p1.y - p2.y, 2);
    const denom = 2 * Math.sqrt(b) * Math.sqrt(c);
    if (denom === 0) return 0;
    const cosVal = Math.max(-1, Math.min(1, (b + c - a) / denom));
    const rad = Math.acos(cosVal);
    return (rad * 180) / Math.PI;
}

function captureAnnotatedFrame(pose, w, h, anglePoints, angleDeg, label) {
    const offCanvas = document.createElement('canvas');
    offCanvas.width = w;
    offCanvas.height = h;
    const ctx = offCanvas.getContext('2d');

    // Draw current video frame as background
    ctx.drawImage(videoElement, 0, 0, w, h);

    // Draw skeleton on top
    drawGolfSkeleton(ctx, pose, offCanvas);

    // Draw orange wrist line
    if (pose[15] && pose[16]) {
        ctx.strokeStyle = '#FF9500';
        ctx.lineWidth = 6;
        ctx.beginPath();
        ctx.moveTo(pose[15].x * w, pose[15].y * h);
        ctx.lineTo(pose[16].x * w, pose[16].y * h);
        ctx.stroke();
    }

    // Draw angle arc + lines
    const [iA, iB, iC] = anglePoints;
    const pA = pose[iA], pB = pose[iB], pC = pose[iC];
    if (pA && pB && pC) {
        const ax = pA.x * w, ay = pA.y * h;
        const bx = pB.x * w, by = pB.y * h;
        const cx = pC.x * w, cy = pC.y * h;

        // Highlight angle lines
        ctx.strokeStyle = '#FF4444';
        ctx.lineWidth = 3;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
        ctx.lineTo(cx, cy);
        ctx.stroke();
        ctx.setLineDash([]);

        // Draw angle arc
        const startAngle = Math.atan2(ay - by, ax - bx);
        const endAngle = Math.atan2(cy - by, cx - bx);
        ctx.strokeStyle = '#FFAA00';
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(bx, by, 30, startAngle, endAngle);
        ctx.stroke();

        // Label
        ctx.font = 'bold 18px Inter, Arial';
        ctx.fillStyle = '#FFAA00';
        ctx.strokeStyle = '#000';
        ctx.lineWidth = 3;
        const labelX = bx + 40;
        const labelY = by - 10;
        ctx.strokeText(`${label}: ${Math.round(angleDeg)}°`, labelX, labelY);
        ctx.fillText(`${label}: ${Math.round(angleDeg)}°`, labelX, labelY);
    }

    return offCanvas.toDataURL('image/png');
}

function processAIFrames(frames) {
    if (frames.length < 10) return null;
    
    // Find Top frame (min Y of right wrist 16)
    let topFrameIdx = 0;
    let minWristY = Infinity;
    for(let i=0; i<frames.length; i++) {
        if(frames[i][16] && frames[i][16].y < minWristY) {
            minWristY = frames[i][16].y;
            topFrameIdx = i;
        }
    }
    
    // Find Impact frame (max Y of right wrist 16 after Top)
    let impactFrameIdx = topFrameIdx;
    let maxWristY = -Infinity;
    for(let i=topFrameIdx; i<frames.length; i++) {
        if(frames[i][16] && frames[i][16].y > maxWristY) {
            maxWristY = frames[i][16].y;
            impactFrameIdx = i;
        }
    }
    
    const topPose = frames[topFrameIdx];
    const impactPose = frames[impactFrameIdx];
    const w = canvasElement.width;
    const h = canvasElement.height;
    
    const metrics = [];
    let score = 100;

    // 1. 肩轉角 (11-12-8) @ Top
    const shoulderTurn = getAngle2D(topPose[11], topPose[12], topPose[8]);
    if (shoulderTurn > 80) {
        metrics.push({ ok: true, name: '肩轉角', text: `肩轉良好 (${Math.round(shoulderTurn)}°)` });
    } else {
        const img = captureAnnotatedFrame(topPose, w, h, [11,12,8], shoulderTurn, '肩轉角');
        metrics.push({ ok: false, name: '肩轉角', text: `肩轉不足 (${Math.round(shoulderTurn)}° vs 目標90°)`, img });
        score -= 5;
    }

    // 2. 髖轉角 (23-8-24) @ Top
    const hipTurn = getAngle2D(topPose[23], topPose[8], topPose[24]);
    if (hipTurn > 40 && hipTurn < 60) {
        metrics.push({ ok: true, name: '髖轉角', text: `髖轉穩定 (${Math.round(hipTurn)}°)` });
    } else {
        const img = captureAnnotatedFrame(topPose, w, h, [23,8,24], hipTurn, '髖轉角');
        metrics.push({ ok: false, name: '髖轉角', text: `髖轉過早 (${Math.round(hipTurn)}° vs 肩轉${Math.round(shoulderTurn)}°)`, img });
        score -= 5;
    }

    // 3. 桿面角 @ Impact
    const clubFace = getAngle2D(impactPose[15], impactPose[16], impactPose[12]);
    if (clubFace > 150) {
        metrics.push({ ok: true, name: '桿面角', text: `桿面方正` });
    } else {
        const img = captureAnnotatedFrame(impactPose, w, h, [15,16,12], clubFace, '桿面角');
        metrics.push({ ok: false, name: '桿面角', text: `桿面可能 open (推右風險)`, img });
        score -= 5;
    }

    // 4. 揮桿路徑
    const pathDeltaX = impactPose[16].x - topPose[16].x;
    if (pathDeltaX < 0.05) {
        metrics.push({ ok: true, name: '揮桿路徑', text: `Inside-in 軌跡良好` });
    } else {
        metrics.push({ ok: false, name: '揮桿路徑', text: `Outside-in 路徑 (外移 ${(pathDeltaX*100).toFixed(1)}cm)` });
        score -= 5;
    }

    // 5. 頭部穩定
    const headTop = topPose[0];
    const headImp = impactPose[0];
    const headDist = headTop && headImp ? Math.sqrt(Math.pow(headTop.x-headImp.x,2) + Math.pow(headTop.y-headImp.y,2)) : 0;
    if (headDist < 0.05) {
        metrics.push({ ok: true, name: '頭部穩定', text: `頭部穩定` });
    } else {
        metrics.push({ ok: false, name: '頭部穩定', text: `頭部晃動過大` });
        score -= 5;
    }

    // 6. 手腕延遲
    const lagAngle = getAngle2D(topPose[13], topPose[15], topPose[16]);
    if (lagAngle < 90) {
        metrics.push({ ok: true, name: '手腕延遲', text: `保持良好 Lag` });
    } else {
        const img = captureAnnotatedFrame(topPose, w, h, [13,15,16], lagAngle, '手腕Lag');
        metrics.push({ ok: false, name: '手腕延遲', text: `過早釋放 (Casting)`, img });
        score -= 5;
    }

    // 7. 脊椎角度
    const spineAngle = getAngle2D(topPose[8], topPose[11], topPose[23]);
    if (spineAngle > 150) {
        metrics.push({ ok: true, name: '脊椎角度', text: `脊椎角度維持` });
    } else {
        const img = captureAnnotatedFrame(topPose, w, h, [8,11,23], spineAngle, '脊椎角');
        metrics.push({ ok: false, name: '脊椎角度', text: `脊椎角度改變 (S型姿勢)`, img });
        score -= 5;
    }

    // 8. Impact同步
    const impactSync = Math.abs((impactPose[11].x - impactPose[12].x) - (impactPose[23].x - impactPose[24].x));
    if (impactSync < 0.05) {
        metrics.push({ ok: true, name: 'Impact同步', text: `肩髖同步到位` });
    } else {
        metrics.push({ ok: false, name: 'Impact同步', text: `身體打開過早` });
        score -= 5;
    }

    return { score, metrics };
}

function generateReport(frames) {
    if (!aiReportContent) return;
    const report = processAIFrames(frames);
    if(!report) {
        aiReportContent.innerHTML = '<p>資料不足，請再錄製一段完整的揮桿動作。</p>';
        return;
    }

    aiScore.innerText = `整體評分：${report.score}/100`;

    const pros = report.metrics.filter(m => m.ok);
    const cons = report.metrics.filter(m => !m.ok);

    let html = `<h3>✅ 優點：</h3>`;
    pros.forEach(p => {
        html += `<div class="report-item"><span>✅</span> <span>${p.text}</span></div>`;
    });

    html += `<h3>❌ 需要改善：</h3>`;
    cons.forEach(c => {
        html += `<div class="report-item"><span>❌</span> <span>${c.text}</span></div>`;
        if (c.img) {
            html += `<img class="report-snapshot" src="${c.img}" alt="${c.name}角度截圖" />`;
        }
    });

    html += `<h3>🎯 改善建議：</h3>`;
    if (cons.length === 0) {
        html += `<div class="report-item"><span>🎯</span> <span>動作極佳，繼續保持！</span></div>`;
    } else {
        if (cons.some(c => c.name === '髖轉角')) {
            html += `<div class="report-item"><span>🎯</span> <span>後揮髖部「保持安穩」，讓肩帶動轉身。</span></div>`;
        }
        if (cons.some(c => c.name === '揮桿路徑')) {
            html += `<div class="report-item"><span>🎯</span> <span>感覺「右手肘貼身體」，避免 over-the-top。</span></div>`;
        }
        if (cons.some(c => c.name === 'Impact同步')) {
            html += `<div class="report-item"><span>🎯</span> <span>Impact前「暫停髖轉」，等肩到位。</span></div>`;
        }
        if (cons.some(c => c.name === '手腕延遲')) {
             html += `<div class="report-item"><span>🎯</span> <span>保持右手腕彎曲，直到通過擊球區。</span></div>`;
        }
        if (!cons.some(c => ['髖轉角','揮桿路徑','Impact同步','手腕延遲'].includes(c.name))) {
            html += `<div class="report-item"><span>🎯</span> <span>注意基礎重心轉移，感覺旋轉發力。</span></div>`;
            html += `<br><div class="report-item"><span>📊</span> <span>擊球預測：輕微 slice，距離損失15碼。</span></div>`;
        }
    }

    aiReportContent.innerHTML = html;
}

if(reanalyzeBtn) {
    reanalyzeBtn.addEventListener('click', () => {
        if(!videoElement.src) return;
        videoElement.currentTime = 0;
        videoElement.play();
        aiReportPanel.style.display = 'none';
        canvasElement.classList.remove('ai-analyzing');
        aiDiagnoseBtn.innerHTML = '🤖 AI診斷';
        poseState.history60 = [];
        detectionLoopId = requestAnimationFrame(renderLoop);
    });
}

if(aiDiagnoseBtn) {
    aiDiagnoseBtn.addEventListener('click', () => {
        if(!videoElement.src || poseState.history60.length === 0) return;
        
        videoElement.pause();
        isAnalyzing = true;
        
        aiDiagnoseBtn.innerHTML = '⏳ 分析中...';
        canvasElement.classList.add('ai-analyzing');
        aiReportPanel.style.display = 'none';
        
        // Simulate 3 seconds of AI processing
        setTimeout(() => {
            isAnalyzing = false;
            canvasElement.classList.remove('ai-analyzing');
            aiDiagnoseBtn.innerHTML = '🤖 重新診斷';
            
            generateReport(poseState.history60);
            aiReportPanel.style.display = 'block';
        }, 3000);
    });
}
