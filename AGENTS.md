# Agent Rules

- Run local visualization services in the foreground terminal only. Do not start backend, frontend, or helper dev servers as hidden/background processes.
- When starting the app, use terminal-attached commands such as `.\scripts\start_all.ps1`, `.\scripts\start_backend.ps1`, or `npm.cmd run dev` so logs remain visible.
- Closing the terminal or pressing `Ctrl+C` must stop the services. If a background process is accidentally created, stop it before continuing.
