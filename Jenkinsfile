// <NOT_REVIEWED>
pipeline {
    agent any 
    
    environment {
    VENV = 'venv'
    }

    stages {
            
        stage('Pre-clean Workspace') {
            steps {
                cleanWs()   // Clean workspace before starting
            }
        }
        stage('Checkout') {
            steps {
                // Jenkins automatically checks out the repository it's monitoring
                checkout scm
            }
        }
        stage('Setup Virtual Environment') {
            steps {
                sh ''' bash -c "
                python3 -m venv ${VENV}
                source ${VENV}/bin/activate
                pip install --upgrade pip setuptools wheel
                "
                '''
      }
    }

    stage('Install Dependencies') {
      steps {
        sh ''' bash -c "
                source ${VENV}/bin/activate
                ls .
                pip install .
                "
            '''
      }
    }

    stage('Build') {
      steps {
        sh ''' bash -c "
        source ${VENV}/bin/activate
        python3 -m compileall -q fairlib/"
        '''
        stash(name: 'compiled-results', includes: 'fairlib/**/*.pyc*')
      }
    }

    stage('Run Unit Tests') {
      steps {
        sh ''' bash -c "
        source ${VENV}/bin/activate
        pip install pytest
        pip install pytest-asyncio
        mkdir test_results
        pytest --junitxml=test_results/test-results.xml
        echo 'Finished Unit Tests'"
        '''
      }
    }


  }
      post {
        always {
            // Collect the JUnit XML test reports
            junit 'test_results/*.xml'

            // Clean workspace after finishing the pipeline
            cleanWs()
        }
    }
}
