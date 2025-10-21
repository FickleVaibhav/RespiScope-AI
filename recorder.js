// Uses MediaRecorder to capture PCM WAV in browsers that support it via an in-browser WAV encoder fallback.
// This implementation creates a WAV from raw audio using OfflineAudioContext if available.
(async () => {
  const recordBtn = document.getElementById('recordBtn');
  const stopBtn = document.getElementById('stopBtn');
  const statusP = document.getElementById('status');
  const resultP = document.getElementById('result');
  let mediaStream, mediaRecorder, audioChunks = [];

  function encodeWAV(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    function writeString(view, offset, string) {
      for (let i = 0; i < string.length; i++) {
        view.setUint8(offset + i, string.charCodeAt(i));
      }
    }
    writeString(view, 0, 'RIFF');
    view.setUint32(4, 36 + samples.length * 2, true);
    writeString(view, 8, 'WAVE');
    writeString(view, 12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(view, 36, 'data');
    view.setUint32(40, samples.length * 2, true);
    let offset = 44;
    for (let i = 0; i < samples.length; i++, offset += 2) {
      let s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([view], { type: 'audio/wav' });
  }

  async function getMicStream() {
    return await navigator.mediaDevices.getUserMedia({ audio: true });
  }

  recordBtn.onclick = async () => {
    resultP.innerText = '';
    statusP.innerText = 'Requesting mic...';
    mediaStream = await getMicStream();
    const audioContext = new (window.AudioContext || window.webkitAudioContext)();
    const source = audioContext.createMediaStreamSource(mediaStream);
    const recorder = audioContext.createScriptProcessor(4096, 1, 1);
    const samples = [];
    recorder.onaudioprocess = e => {
      const input = e.inputBuffer.getChannelData(0);
      samples.push(new Float32Array(input));
    };
    source.connect(recorder);
    recorder.connect(audioContext.destination);
    statusP.innerText = 'Recording...';
    recordBtn.disabled = true;
    stopBtn.disabled = false;

    stopBtn.onclick = async () => {
      // stop nodes
      recorder.disconnect();
      source.disconnect();
      mediaStream.getTracks().forEach(t => t.stop());
      // flatten samples
      const flat = Float32Array.from([].concat(...samples.map(a => Array.from(a))));
      const wavBlob = encodeWAV(flat, audioContext.sampleRate);
      statusP.innerText = 'Uploading...';
      const fd = new FormData();
      fd.append('audio_data', wavBlob, 'rec.wav');
      const resp = await fetch('/upload', { method: 'POST', body: fd });
      const j = await resp.json();
      if (resp.ok) {
        resultP.innerText = `Prediction: ${j.label} (confidence: ${(j.confidence*100).toFixed(1)}%)`;
      } else {
        resultP.innerText = `Error: ${JSON.stringify(j)}`;
      }
      statusP.innerText = 'Idle';
      recordBtn.disabled = false;
      stopBtn.disabled = true;
    };
  };
})();
