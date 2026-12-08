#!/usr/bin/env bash




EXECUTION_DIR=$(dirname "$0")

if [[ -n "$HELIX_DUMP_FOLDER" ]]; then
  export DOTNET_DbgEnableMiniDump=1
  export DOTNET_EnableCrashReport=1
  export DOTNET_DbgMiniDumpName="$HELIX_DUMP_FOLDER/coredump.%p.%t.dmp"
  export DOTNET_CreateDumpDiagnostics=1
fi




# ========================= BEGIN Test Execution =============================

echo ----- start $(date) ===============  To repro directly: =====================================================

echo pushd $EXECUTION_DIR

echo ${runCommand}

echo popd

echo ===========================================================================================================

pushd $EXECUTION_DIR

${runCommand}

test_exitcode=$?

if [[ -s testResults.xml ]]; then

  has_test_results=1;

fi;

popd

echo ----- end $(date) ----- exit code $test_exitcode ----------------------------------------------------------

# ========================= END Test Execution ===============================




# The tests either failed or crashed, copy output files

if [[ "$test_exitcode" != "0" && "$HELIX_WORKITEM_UPLOAD_ROOT" != "" ]]; then

  tar -czf $HELIX_WORKITEM_UPLOAD_ROOT/TestOutput.tar.gz $EXECUTION_DIR/TestOutput/

fi




# The Helix reporter normally uploads xUnit failures and expects successful work items.
# Without it, preserve the xUnit exit code so failed tests fail the Helix work item.

# The xunit console runner returns 1 when tests fail

if [[ "$test_exitcode" == "1" && "$has_test_results" == "1" && "$ML_FAIL_ON_TEST_FAILURE" != "true" ]]; then

  if [ -n "$HELIX_WORKITEM_PAYLOAD" ]; then

    exit 0

  fi

fi




exit $test_exitcode