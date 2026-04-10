import { useEffect, useRef, useState } from "react";
import { HandLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const handLandmarkerRef = useRef(null);
  const animationRef = useRef(null);
  const [isLoading, setIsLoading] = useState(true);
  const [handCount, setHandCount] = useState(0);

  useEffect(() => {
    initHandTracking();
    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
    };
  }, []);

  const initHandTracking = async () => {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
    );
    handLandmarkerRef.current = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numHands: 2,
    });
    await startCamera();
  };

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 1280, height: 720 },
        audio: false,
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => {
          videoRef.current.play();
          setIsLoading(false);
          detectHands();
        };
      }
    } catch (err) {
      console.error("Camera error:", err);
    }
  };

  const detectHands = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || !handLandmarkerRef.current) return;

    const ctx = canvas.getContext("2d");
    const results = handLandmarkerRef.current.detectForVideo(
      video,
      performance.now()
    );

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (results.landmarks && results.landmarks.length > 0) {
      setHandCount(results.landmarks.length);

      // Draw each hand skeleton
      results.landmarks.forEach((hand) => {
        drawHand(ctx, hand, canvas.width, canvas.height);
      });

      // Draw elastic band when 2 hands detected
      if (results.landmarks.length === 2) {
        const hand1 = results.landmarks[0];
        const hand2 = results.landmarks[1];

        // Index fingertip = landmark 8
        const finger1 = {
          x: hand1[8].x * canvas.width,
          y: hand1[8].y * canvas.height,
        };
        const finger2 = {
          x: hand2[8].x * canvas.width,
          y: hand2[8].y * canvas.height,
        };

        drawElasticBand(ctx, finger1, finger2);
      }
    } else {
      setHandCount(0);
    }

    animationRef.current = requestAnimationFrame(detectHands);
  };

  const drawElasticBand = (ctx, p1, p2) => {
    // Calculate distance between fingers
    const dx = p2.x - p1.x;
    const dy = p2.y - p1.y;
    const distance = Math.sqrt(dx * dx + dy * dy);

    // Stretch factor — more distance = more stretched
    const stretchFactor = Math.min(distance / 200, 3);

    // Color changes: green → yellow → red as it stretches
    const r = Math.min(255, Math.floor(stretchFactor * 120));
    const g = Math.max(0, Math.floor(255 - stretchFactor * 80));
    const bandColor = `rgb(${r}, ${g}, 80)`;

    // Midpoint for sag effect
    const midX = (p1.x + p2.x) / 2;
    const midY = (p1.y + p2.y) / 2;

    // Sag increases with distance (like real elastic)
    const sag = distance * 0.15 * stretchFactor;

    // Draw multiple lines for thickness effect
    for (let i = 0; i < 3; i++) {
      const offset = (i - 1) * 3;
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y + offset);
      ctx.quadraticCurveTo(
        midX,
        midY + sag + offset,
        p2.x,
        p2.y + offset
      );
      ctx.strokeStyle = bandColor;
      ctx.lineWidth = 4 - i;
      ctx.globalAlpha = 1 - i * 0.2;
      ctx.stroke();
    }

    ctx.globalAlpha = 1;

    // Glow effect on fingertip anchor points
    [p1, p2].forEach((p) => {
      const gradient = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, 20);
      gradient.addColorStop(0, bandColor);
      gradient.addColorStop(1, "transparent");
      ctx.beginPath();
      ctx.arc(p.x, p.y, 20, 0, Math.PI * 2);
      ctx.fillStyle = gradient;
      ctx.fill();
    });
  };

  const drawHand = (ctx, landmarks, width, height) => {
    const connections = [
      [0, 1], [1, 2], [2, 3], [3, 4],
      [0, 5], [5, 6], [6, 7], [7, 8],
      [0, 9], [9, 10], [10, 11], [11, 12],
      [0, 13], [13, 14], [14, 15], [15, 16],
      [0, 17], [17, 18], [18, 19], [19, 20],
      [5, 9], [9, 13], [13, 17],
    ];

    ctx.strokeStyle = "#00FF88";
    ctx.lineWidth = 2;
    connections.forEach(([a, b]) => {
      const pointA = landmarks[a];
      const pointB = landmarks[b];
      ctx.beginPath();
      ctx.moveTo(pointA.x * width, pointA.y * height);
      ctx.lineTo(pointB.x * width, pointB.y * height);
      ctx.stroke();
    });

    landmarks.forEach((point, index) => {
      const x = point.x * width;
      const y = point.y * height;
      const isFingertip = [4, 8, 12, 16, 20].includes(index);
      ctx.beginPath();
      ctx.arc(x, y, isFingertip ? 8 : 4, 0, Math.PI * 2);
      ctx.fillStyle = isFingertip ? "#FF3366" : "#00FF88";
      ctx.fill();
    });
  };

  return (
    <div style={{
      width: "100vw",
      height: "100vh",
      background: "black",
      display: "flex",
      justifyContent: "center",
      alignItems: "center",
      flexDirection: "column"
    }}>
      {isLoading && (
        <p style={{ color: "white", fontSize: "20px", position: "absolute" }}>
          Loading hand tracking AI...
        </p>
      )}

      <div style={{
        position: "absolute",
        top: 20,
        left: 20,
        color: "#00FF88",
        fontSize: "18px",
        zIndex: 10,
        fontFamily: "monospace"
      }}>
        Hands detected: {handCount}
      </div>

      {/* Instruction */}
      <div style={{
        position: "absolute",
        top: 20,
        left: "50%",
        transform: "translateX(-50%)",
        color: "white",
        fontSize: "16px",
        zIndex: 10,
        fontFamily: "monospace",
        opacity: 0.7
      }}>
        👆 Point both index fingers to stretch the band!
      </div>

      <div style={{ position: "relative" }}>
        <video
          ref={videoRef}
          style={{
            width: "1280px",
            height: "720px",
            transform: "scaleX(-1)"
          }}
        />
        <canvas
          ref={canvasRef}
          width={1280}
          height={720}
          style={{
            position: "absolute",
            top: 0,
            left: 0,
            transform: "scaleX(-1)"
          }}
        />
      </div>
    </div>
  );
}

export default App;