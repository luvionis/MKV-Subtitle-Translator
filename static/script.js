
document.addEventListener('DOMContentLoaded', () => {
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');
    const startBtn = document.getElementById('start-btn');
    const logWindow = document.getElementById('log-window');
    const progressBar = document.getElementById('progress-bar');
    const statusBadge = document.getElementById('status-badge');

    // Tab Switching
    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            tabBtns.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.add('hidden'));

            btn.classList.add('active');
            document.getElementById(btn.dataset.tab).classList.remove('hidden');
        });
    });

    // Dependency Check
    async function checkDeps() {
        try {
            const resp = await fetch('/api/check-deps');
            const data = await resp.json();
            if (data.status === 'ok') {
                statusBadge.textContent = 'System Ready';
                statusBadge.style.color = '#22c55e';
            } else {
                statusBadge.textContent = `Missing: ${data.missing.join(', ')}`;
                statusBadge.style.color = '#ef4444';
            }
        } catch (e) {
            statusBadge.textContent = 'Server Offline';
        }
    }

    // Start Translation
    startBtn.addEventListener('click', async () => {
        const settings = {
            mode: document.getElementById('mode-select').value,
            file_path: document.getElementById('target-path').value,
            folder_path: document.getElementById('target-path').value,
            target_code: document.getElementById('lang-select').value,
            target_lang: 'Turkish',
            engine: document.getElementById('engine-select').value,
            model_path: document.getElementById('model-input').value,
            model_name: document.getElementById('model-input').value,
            api_base: 'http://localhost:11434'
        };

        startBtn.disabled = true;
        logWindow.innerHTML = 'Initializing...<br>';

        try {
            const resp = await fetch('/api/start', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(settings)
            });
            const data = await resp.json();
            if (data.status === 'success') {
                pollStatus();
            } else {
                addLog(`Error: ${data.message}`);
                startBtn.disabled = false;
            }
        } catch (e) {
            addLog(`Error: ${e.message}`);
            startBtn.disabled = false;
        }
    });

    function addLog(msg) {
        logWindow.innerHTML += `${msg}<br>`;
        logWindow.scrollTop = logWindow.scrollHeight;
    }

    async function pollStatus() {
        const interval = setInterval(async () => {
            try {
                const resp = await fetch('/api/status');
                const data = await resp.json();

                // Update Progress
                if (data.total_count > 0) {
                    const pct = (data.processed_count / data.total_count) * 100;
                    progressBar.style.width = `${pct}%`;
                }

                // Update Logs
                logWindow.innerHTML = data.logs.join('<br>');
                logWindow.scrollTop = logWindow.scrollHeight;

                if (!data.is_running) {
                    clearInterval(interval);
                    startBtn.disabled = false;
                    addLog('--- Finished ---');
                }
            } catch (e) {
                console.error(e);
            }
        }, 1000);
    }

    checkDeps();
});
