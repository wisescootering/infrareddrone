# -*- coding: utf-8 -*-
# --------------------------------------------------------------------------------
#   IR_drone interactive Phase 3
#   Process preprocessed radiometric calibration.
# ---------------------------------------------------------------------------------
from PyQt6.QtCore import QObject, QProcess, QProcessEnvironment, pyqtSignal
from pathlib import Path


class CalibrationAlignmentRunner(QObject):
    """
    Run the synchronization-image alignment process for radiometric calibration.
    """

    output = pyqtSignal(str)
    completed = pyqtSignal(int, str)  # exit code, error message

    def __init__(
        self,
        program: str,
        arguments: list,
        working_directory: Path,
        environment: QProcessEnvironment,
        parent=None,
    ):
        super().__init__(parent)

        self.program = program
        self.arguments = list(arguments)
        self.working_directory = Path(working_directory)
        self.environment = environment

        self.process = None
        self._partial = ""
        self._tail = []

    def start(self) -> None:
        """Start the alignment subprocess."""

        if self.process is not None:
            return

        self._partial = ""
        self._tail = []

        process = QProcess(self)
        process.setProcessChannelMode(
            QProcess.ProcessChannelMode.MergedChannels
        )
        process.setProcessEnvironment(self.environment)
        process.setWorkingDirectory(str(self.working_directory))

        process.readyReadStandardOutput.connect(self._read)
        process.finished.connect(self._on_finished)
        process.errorOccurred.connect(self._on_error)

        self.process = process

        self.output.emit(
            f"Starting calibration alignment:\n"
            f"{self.program} {' '.join(self.arguments)}"
        )

        process.start(self.program, self.arguments)

    def _read(self, final: bool = False) -> None:
        """Read and forward subprocess output."""

        if self.process is None:
            return

        text = self._partial + bytes(
            self.process.readAllStandardOutput()
        ).decode("utf-8", errors="replace")

        lines = text.split("\n")

        if final:
            self._partial = ""
        else:
            self._partial = lines.pop()

        for line in (line.rstrip("\r") for line in lines):
            if line.strip():
                self._tail = (self._tail + [line])[-12:]
                self.output.emit(line)

        if final and self._partial:
            self.output.emit(self._partial.rstrip("\r"))
            self._partial = ""

    def _on_error(self, error) -> None:
        """Handle process startup errors."""

        if (
            error == QProcess.ProcessError.FailedToStart
            and self.process is not None
        ):
            message = (
                "Unable to start calibration alignment: "
                + self.process.errorString()
            )
            self._finish(-1, message)

    def _on_finished(self, exit_code: int, exit_status) -> None:
        """Handle normal or abnormal process termination."""

        self._read(final=True)

        error = ""

        if exit_status != QProcess.ExitStatus.NormalExit:
            error = (
                "Calibration alignment was stopped "
                "or terminated unexpectedly."
            )
        elif exit_code != 0:
            error = (
                f"Calibration alignment failed (exit code {exit_code}).\n\n"
                + "\n".join(self._tail[-6:])
            )

        self._finish(exit_code, error)

    def _finish(self, exit_code: int, error: str) -> None:
        """Release the process and notify the caller."""

        if self.process is None:
            return

        self.process.deleteLater()
        self.process = None

        self.completed.emit(exit_code, error)