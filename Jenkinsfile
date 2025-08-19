pipeline {
  agent any

  options {
    timestamps()
    skipDefaultCheckout(true)
  }

  environment {
    PYTHON = 'python3'
  }

  stages {
    stage('Checkout') {
      steps {
        checkout scm
      }
    }

    stage('Set up Python with uv') {
      steps {
        sh '''
          set -euxo pipefail
          export HOME="${HOME:-/var/jenkins_home}"
          # Add (don't clobber) PATH entries for uv and cargo
          export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

          ${PYTHON} -V
          # Install uv if not present
          if ! command -v uv >/dev/null 2>&1; then
            curl -LsSf https://astral.sh/uv/install.sh | sh
          fi
          uv --version
          # Create and sync environment from lockfile
          uv sync --frozen
          # Install the package in development mode to fix import issues
          uv run pip install -e .
        '''
      }
    }

    stage('Test') {
      steps {
        sh '''
          set -euxo pipefail
          export HOME="${HOME:-/var/jenkins_home}"
          # Ensure uv is in PATH (both .local/bin and .cargo/bin)
          export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
          mkdir -p reports
          # Use uv to run pytest inside the managed environment
          uv run pytest -q --maxfail=1 --disable-warnings --junitxml=reports/junit.xml
        '''
      }
      post {
        always {
          junit 'reports/junit.xml'
          archiveArtifacts artifacts: 'reports/**', onlyIfSuccessful: false
        }
      }
    }
  }

  post {
    always {
      cleanWs()
    }
  }
}
