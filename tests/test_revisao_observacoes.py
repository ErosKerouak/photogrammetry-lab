"""Testes da reprojeção excluída, da interface de persistência e das rodadas 07F."""
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
from photogrammetry_lab.dados_selecao import KEY, load_vertices, save_json, save_table
from photogrammetry_lab.fotogrametria import ground_to_pixels
from photogrammetry_lab.reconstrucao_telhados import FIT_KEY, RUN_OPTIONS, XYZ, file_hash, process_intersection, require_keys
from photogrammetry_lab.revisao_observacoes import (
    CHANGE_FILES, MANIFEST_E, OBS_FILE, REVIEW_DATA, ReviewThresholds, StaleReviewError,
    checked_hashes, compute_predictions, detect_vertex_swaps, propagate_prediction_covariance,
    validate_review_inputs,
)
from photogrammetry_lab.rodadas_revisao import (
    ReviewSession, _equivalent_fits, apply_review_changes, compare_review_rounds,
    recover_transactions, simulate_observation_change,
)
from photogrammetry_lab import rodadas_revisao as rounds


class PredictionTests(unittest.TestCase):
    def fixture(self, perturbation=(0.,0.), pending=False):
        images = ("A","B","C","D")
        eop = pd.DataFrame(dict(X0=[0.,35.,0.,24.],Y0=[0.,0.,30.,23.],Z0=[100.]*4,
                                omega=[0.]*4,phi=[0.]*4,kappa=[0.]*4),index=images)
        point = np.array([7.,10.,6.])
        confirmed = {}
        for image in images:
            confirmed[image] = ground_to_pixels(eop,image,point)[0][0].copy()
        actual = confirmed["D"].copy()
        confirmed["D"] += np.array(perturbation)
        count = 3 if pending else 4
        inputs = dict(plan=dict(images=images,exterior=eop,compositions={},observations=pd.DataFrame([
                ("E","V01",image,*confirmed[image],"medido","manual") for image in images[:count]],
                columns=[*KEY,"col_obs","row_obs","status","origem"])),
            reconstruction={"parameters":{"adjustment":RUN_OPTIONS}},
            tables=dict(pending=pd.DataFrame([("E","V01","D")] if pending else [],columns=KEY)))
        outs = {key:[] for key in ("solutions","covariances","stochastic","residuals")}
        for n,photos in enumerate((images,images[:3],("A","B","D"),("A","C","D"),("B","C","D"),
                                   ("A","B"),("A","C"),("B","C"))):
            cid = f"K{n}"
            inputs["plan"]["compositions"][cid] = photos
            pixels = pd.DataFrame({i:confirmed[i] for i in photos},index=["col_obs","row_obs"]).T.assign(
                origem="manual",status="medido")
            fit = process_intersection(eop,photos,pixels,options=RUN_OPTIONS)
            keys = dict(building_id="E",vertex_id="V01",configuration_id=cid)
            for name in outs:
                outs[name].extend(keys | row for row in fit[name])
            outs["solutions"][-1]["images_required"] = " ".join(photos)
            outs["solutions"][-1]["max_acute_angle_deg"] = 21.
        tables = inputs["tables"]
        tables.update({k:pd.DataFrame(v) for k,v in outs.items()})
        tables["covariance"] = tables.pop("covariances")
        ref = tables["solutions"].iloc[1 if pending else 0]
        tables["references"] = pd.DataFrame([ref]).rename(columns={
            "configuration_id":"reference_configuration_id","valid_solution":"reference_valid"})
        return inputs,actual

    def test_subsets_and_independent_prediction(self):
        data, actual = self.fixture((19.,-32.))
        with patch("photogrammetry_lab.intersecao_fotogrametrica.intersect_point",side_effect=AssertionError("Novo ajustamento")):
            held,pending = compute_predictions(data)
        self.assertTrue(pending.empty)
        target = held.loc[held.image.eq("D")].iloc[0]
        self.assertTrue(target.prediction_valid)
        self.assertEqual(target.fit_images,"A B C")
        self.assertEqual(target.fit_configuration_id,"K1")
        np.testing.assert_allclose([target.predicted_col_px,target.predicted_row_px],actual,atol=1e-6)
        np.testing.assert_allclose([target.error_col_px,target.error_row_px],[19,-32],atol=1e-6)

    def test_noise_free_and_withheld_matches_exact(self):
        data,_ = self.fixture()
        held,_ = compute_predictions(data)
        self.assertTrue(held.prediction_valid.all())
        self.assertLess(held.prediction_error_px.max(),1e-6)
        data["tables"]["solutions"].loc[lambda x:x.configuration_id.eq("K1"),"valid_solution"]=False
        held,_ = compute_predictions(data)
        row = held.loc[held.image.eq("D")].iloc[0]
        self.assertFalse(row.prediction_valid)
        self.assertEqual(row.prediction_status,"fit_invalid")

    def test_pending_projects_without_creating_a_measurement(self):
        data,_ = self.fixture(pending=True)
        _,pending=compute_predictions(data)
        self.assertEqual(len(pending),1)
        self.assertTrue(pending.iloc[0].prediction_valid)
        self.assertTrue(pd.isna(pending.iloc[0].col_obs))
        self.assertEqual(len(data["plan"]["observations"]),3)

    def test_swaps_and_close_correct_measurements(self):
        points = pd.DataFrame(dict(building_id=["E"]*4,vertex_id=["V01","V02","V03","V04"],image=["A"]*4,
            col_obs=[130.,100.,157.,158.],row_obs=[20.]*4,predicted_col_px=[101.,129.,157.1,157.9],
            predicted_row_px=[20.]*4,fit_rmse_2d_px=[1.]*4,prediction_valid=[True]*4))
        immutable = points.copy(deep=True)
        swaps = detect_vertex_swaps(points,ReviewThresholds())
        self.assertEqual(list(zip(swaps.vertex_id,swaps.other_vertex_id)),[("V01","V02")])
        self.assertGreater(swaps.iloc[0].gain_pct,99)
        pd.testing.assert_frame_equal(immutable,points)

    def test_covariance_psd_symmetric_and_numeric(self):
        jac = [[2.,0.,1.],[0.,3.,2.]]
        prior = np.diag([1.,4.,9.])
        e = np.array([4.,-7.])
        pred, err, q = propagate_prediction_covariance(jac,prior,.5,e)
        np.testing.assert_allclose(pred,[[13,18],[18,72]])
        np.testing.assert_allclose(err,pred+.25*np.eye(2))
        np.testing.assert_allclose(q,e@np.linalg.solve(err,e))
        self.assertTrue((np.linalg.eigvalsh(err)>0).all())
        with self.assertRaises(ValueError):
            propagate_prediction_covariance(jac,-prior,.5)
        with self.assertRaises(ValueError):
            propagate_prediction_covariance([[0,1]],prior,.5)

    def test_duplicate_measurement_key_fails(self):
        table=pd.DataFrame([("E","V01","A")]*2,columns=KEY)
        with self.assertRaises(ValueError):
            require_keys(table,KEY,"duplicata")


class SessionTests(unittest.TestCase):
    """Cópias de trabalho dos produtos da 06 para testar a persistência da 07F.

    Correção, troca e simulação usam as medições confirmadas de E03/V03 e
    E03/V04 em I_574. A edição de referência usa E03/V03 em I_357.
    """

    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        for d in ("code","paper","data"):
            (self.root/d).mkdir()
        required=tuple(CHANGE_FILES)+(
            Path("data/raw/Pa_exte_trabalho.txt"),Path("data/processed/05_recobrimentos/zona_triagem_com_margem.wkt"),
            *(CHANGE_FILES[0].parent/name for name in ("configuracao.json","edificacoes_candidatas.csv",
                                                      "propostas_correspondencia.csv","visibilidade_edificacoes.csv")))
        self.scientific_hashes = {str(path): file_hash(ROOT / path) for path in required}
        for path in required:
            (self.root/path).parent.mkdir(parents=True,exist_ok=True)
            copyfile(ROOT/path,self.root/path)
        for im in ("i_574.jpg","i_357.jpg","i_575.jpg"):
            (self.root/"data/raw"/im).symlink_to(ROOT/"data/raw"/im)

        tasks = [
            ("swap", "E03", "V03", "I_574", "V04", "swap"),
            ("correct", "E03", "V03", "I_574", None, "severe"),
            ("reference", "E03", "V03", "I_357", None, "severe"),
        ]
        selection = rounds._selection(self.root)
        additional_images = [
            image for image, jpeg in selection.jpeg_paths.items()
            if image != selection.ref and jpeg is not None
        ]
        reserved_buildings = {task[1] for task in tasks}
        confirmed = selection.confirmed_observations()
        eligible = confirmed.loc[
            confirmed.image.isin(additional_images) & ~confirmed.building_id.isin(reserved_buildings)
        ].set_index(KEY).sort_index()
        self.assertFalse(eligible.empty, "A fixture requer uma medição confirmada em fotografia adicional.")
        preferred = ("E01", "V01", "I_575")
        self.pending_key = preferred if preferred in eligible.index else eligible.index[0]
        self.pending_pixel = tuple(float(eligible.loc[self.pending_key, col]) for col in ("col_obs", "row_obs"))

        # O histórico temporário é a fonte das tabelas derivadas e do instantâneo.
        selection.review_log.save([
            *selection.review_log.load(),
            dict(zip(KEY, self.pending_key)) | {
                "status": "pendente", "col_obs": None, "row_obs": None, "origem": "",
                "observacoes": "Pendência preparada para o teste.", "acao": "fixture",
            },
        ])
        selection._sync_observation_exports()

        self.hashes={str(name):file_hash(self.root/name) for name in CHANGE_FILES}
        home=self.root/REVIEW_DATA/"rounds"/"round_test"
        home.mkdir(parents=True)
        before=home/"source"/CHANGE_FILES[2]
        before.parent.mkdir(parents=True)
        copyfile(self.root/CHANGE_FILES[2],before)
        tasks.append(("pending", *self.pending_key, None, "pending"))
        queue = pd.DataFrame(tasks, columns=["task_id", *KEY, "other_vertex_id", "category"])
        queue_path = home / "queue.csv"
        save_table(queue, queue_path)
        snapshot_hashes = {str(path.relative_to(home)): file_hash(path) for path in (before, queue_path)}
        save_json(dict(round_id="round_test",analysis_id="version",reconstruction_execution_id="execution",
                       source_hashes=self.hashes,selected={"C01":"I_357 I_574"},thresholds={"residual_px":3.},
                       snapshot_hashes=snapshot_hashes,created_at="2026-12-04T00:00:00+00:00"),home/"snapshot.json")
        self.session=ReviewSession(self.root,home)

    def source(self, path):
        return pd.read_csv(self.root/path,float_precision="round_trip").set_index(KEY)

    def test_manual_apply_updates_only_key_and_history(self):
        before=self.source(OBS_FILE)
        key=("E03","V03","I_574")
        old=before.loc[key,["col_obs","row_obs"]].to_numpy(float)
        new=old+[.21,.31]
        self.session.propose("correct","correct","Teste","Clique conferido",pixel=new,visual_confirmed=True)
        self.assertEqual(self.hashes,{str(p):file_hash(self.root/p) for p in CHANGE_FILES})
        with self.assertRaises(ValueError):
            apply_review_changes(self.session,"Teste")
        report=apply_review_changes(self.session,"Teste",confirmed=True)
        after=self.source(OBS_FILE)
        np.testing.assert_array_equal(after.loc[key,["col_obs","row_obs"]].to_numpy(float),new)
        pd.testing.assert_frame_equal(before.drop(index=key),after.drop(index=key))
        last=json.loads((self.root/CHANGE_FILES[1]).read_text())[-1]
        self.assertEqual(last["origem"],"manual")
        self.assertEqual(last["revisao_07f"]["reviewer"],"Teste")
        self.assertTrue(report["reprocessing_required"])
        selected=rounds._selection(self.root)
        published=pd.read_csv(self.root/CHANGE_FILES[4],float_precision="round_trip")
        pd.testing.assert_frame_equal(published,selected.intersection_diagnostics())
        self.assertTrue(self.session.state()["closed"])

    def test_swap_rollback_with_durable_backups_and_valid_retry(self):
        before=self.source(OBS_FILE)
        self.session.propose("swap","swap","Teste","Troca conferida",visual_confirmed=True)
        source_copy=rounds._atomic_copy
        failed=False
        def fail_once(src,dst):
            nonlocal failed
            if dst==self.root/OBS_FILE and "after" in src.parts and not failed:
                failed=True
                raise OSError("Falha simulada na publicação")
            return source_copy(src,dst)
        with patch.object(rounds,"_atomic_copy",side_effect=fail_once):
            with self.assertRaises(OSError):
                apply_review_changes(self.session,"Teste",confirmed=True)
        self.assertEqual(self.hashes,{str(p):file_hash(self.root/p) for p in CHANGE_FILES})
        self.assertEqual(len(self.session.proposals()),1)
        apply_review_changes(self.session,"Teste",confirmed=True)
        a,b=[("E03",v,"I_574") for v in ("V03","V04")]
        after=self.source(OBS_FILE)
        np.testing.assert_array_equal(after.loc[[a,b],["col_obs","row_obs"]],before.loc[[b,a],["col_obs","row_obs"]])
        recover_transactions(self.root)
        np.testing.assert_array_equal(self.source(OBS_FILE).loc[[a,b],["col_obs","row_obs"]],
                                      before.loc[[b,a],["col_obs","row_obs"]])
        self.assertEqual(len(list((self.root/REVIEW_DATA/"transactions").glob("*/journal.json"))),2)

    def test_reference_preserves_order_topology_and_other_images(self):
        key=("E03","V03","I_357")
        original=self.source(OBS_FILE)
        pixels=original.loc[key,["col_obs","row_obs"]].to_numpy(float)+[.08,.06]
        old=pd.read_csv(self.root/CHANGE_FILES[0])
        self.session.propose("reference","correct","Teste","Referência conferida",pixel=pixels,visual_confirmed=True)
        result=apply_review_changes(self.session,"Teste",confirmed=True)
        current=pd.read_csv(self.root/CHANGE_FILES[0])
        pd.testing.assert_frame_equal(old[["building_id","vertex_id","ordem","ativo","contorno_concluido"]],
                                      current[["building_id","vertex_id","ordem","ativo","contorno_concluido"]])
        pd.testing.assert_frame_equal(original.drop(index=key),self.source(OBS_FILE).drop(index=key))
        self.assertTrue(result["reference_vertices_changed"])

    def test_clicked_pending_measurement_updates_availability(self):
        key = self.pending_key
        vertex_key = key[:2]
        pixels = ["col_obs", "row_obs"]
        vertices = load_vertices(self.root / CHANGE_FILES[0]).set_index(KEY[:2])
        self.assertTrue(vertices.loc[vertex_key, "ativo"])
        self.assertNotEqual(key[2], vertices.loc[vertex_key, "image"])
        plan = self.source(CHANGE_FILES[2])
        self.assertIn(key, plan.index)
        self.assertEqual(plan.loc[key, "status"], "pendente")
        self.assertTrue(plan.loc[key, pixels].isna().all())
        pd.testing.assert_frame_equal(plan, self.session.plan_before(), check_exact=True)
        self.assertEqual(tuple(self.session.queue().set_index("task_id").loc["pending", KEY]), key)
        self.assertEqual(checked_hashes(self.root, self.session.metadata["source_hashes"]), [])
        self.assertEqual(checked_hashes(self.session.directory, self.session.metadata["snapshot_hashes"]), [])

        before = self.source(OBS_FILE)
        self.assertNotIn(key, before.index)
        readiness_path = self.root / CHANGE_FILES[4]
        readiness_before = pd.read_csv(readiness_path).set_index(KEY[:2]).loc[vertex_key]
        self.assertNotIn(key[2], readiness_before.fotos_confirmadas.split())
        with self.assertRaisesRegex(ValueError, "posição válida clicada"):
            self.session.propose("pending", "confirm_pending", "Teste", "Sem clique", visual_confirmed=True)
        self.assertNotIn("pending", self.session.proposals())

        clicked = self.pending_pixel
        self.session.propose("pending", "confirm_pending", "Teste", "Clique de teste em cópia",
                             pixel=clicked, visual_confirmed=True)
        impact = apply_review_changes(self.session, "Teste", confirmed=True)
        after = self.source(OBS_FILE)
        np.testing.assert_array_equal(after.loc[key, pixels].to_numpy(float), clicked)
        pd.testing.assert_frame_equal(before, after.drop(index=key), check_exact=True)
        final_plan = self.source(CHANGE_FILES[2])
        self.assertEqual(final_plan.loc[key, "status"], "medido_revisado")
        np.testing.assert_array_equal(final_plan.loc[key, pixels].to_numpy(float), clicked)
        pd.testing.assert_frame_equal(plan.drop(index=key), final_plan.drop(index=key), check_exact=True)
        readiness_after = pd.read_csv(readiness_path).set_index(KEY[:2]).loc[vertex_key]
        self.assertEqual(readiness_after.n_fotos_confirmadas, readiness_before.n_fotos_confirmadas + 1)
        self.assertEqual(set(readiness_after.fotos_confirmadas.split()),
                         set(readiness_before.fotos_confirmadas.split()) | {key[2]})
        self.assertTrue(impact["availability_changed"])
        self.assertTrue(impact["observations_changed"])
        self.assertEqual(checked_hashes(self.session.directory, self.session.metadata["snapshot_hashes"]), [])
        self.assertEqual(checked_hashes(ROOT, self.scientific_hashes), [])

    def test_version_guard_and_resume(self):
        self.session.move("swap")
        resumed=ReviewSession(self.root,self.session.directory)
        self.assertEqual(resumed.state()["cursor"],"swap")
        self.session.propose("swap","swap","Teste","Revisão",visual_confirmed=True)
        with (self.root/OBS_FILE).open("a") as stream:
            stream.write("\n")
        bad = self.root/MANIFEST_E
        bad.parent.mkdir(parents=True,exist_ok=True)
        save_json(dict(execution_status="finished",products_current=True,input_hashes=self.hashes),bad)
        with self.assertRaisesRegex(StaleReviewError,"Entradas alteradas"):
            validate_review_inputs(self.root)
        with self.assertRaises(StaleReviewError):
            apply_review_changes(resumed,"Teste",confirmed=True)

    def test_no_images_and_close_without_changes(self):
        (self.root/"data/raw/i_574.jpg").unlink()
        with self.assertRaises(FileNotFoundError):
            self.session.propose("swap","swap","Teste","Revisão",visual_confirmed=True)
        self.session.propose("swap","defer","Teste")
        self.session.undo("swap")
        self.session.close("Teste","Encerrada para fins de teste",confirmed=True)
        self.assertTrue(self.session.state()["closed"])
        self.assertEqual(self.hashes,{str(p):file_hash(self.root/p) for p in CHANGE_FILES})
        self.assertEqual(len(self.session.state()["events"]),3)

    def test_simulation_only_touches_memory(self):
        # Simula a troca no instantâneo temporário da sessão.
        plan = self.session.plan_before()
        keys = [("E03","V03","I_574"),("E03","V04","I_574")]
        pixels = ["col_obs","row_obs"]
        plan.loc[keys,pixels] = plan.loc[keys,pixels].to_numpy()[::-1]
        snapshot = self.session.directory/"source"/CHANGE_FILES[2]
        save_table(plan.reset_index(), snapshot)
        snapshot_hash = file_hash(snapshot)
        self.session.propose("swap","swap","Teste","Revisão",visual_confirmed=True)
        selection=rounds._selection(self.root)
        result=simulate_observation_change(self.session,"swap",selection.eop,RUN_OPTIONS)
        self.assertEqual(len(result),2)
        self.assertTrue((result.simulated_rmse_2d_px < result.before_rmse_2d_px).all())
        self.assertEqual(file_hash(snapshot),snapshot_hash)
        self.assertEqual(self.hashes,{str(p):file_hash(self.root/p) for p in CHANGE_FILES})

    def test_comparison_and_preserved_snapshots(self):
        columns=[*FIT_KEY,"images_required","valid_solution","rmse_2d_px","variance_factor",*XYZ]
        before=pd.DataFrame([
            ("E","V01","a","A B C",True,2.,4.,2.,0.,0.),
            ("E","V02","b","A C",True,5.,9.,0.,0.,0.),
            ("E","V03","c","A C",False,np.nan,np.nan,np.nan,np.nan,np.nan),
        ],columns=columns)
        after=pd.DataFrame([
            ("E","V01","new","C A B",True,1.,1.,5.,0.,0.),
            ("E","V02","b","A B",True,1.,1.,1.,0.,0.),
            ("E","V03","c","A C",True,1.,1.,0.,0.,0.),
        ],columns=columns)
        fits=_equivalent_fits(before,after)
        self.assertEqual(fits.vertex_id.tolist(),["V01"])
        self.assertEqual(fits.shift_3d_m.tolist(),[3.])
        old=self.session.directory
        new=old.parent/"round_new"
        new.mkdir()
        for folder,frame in [(old,before),(new,after)]:
            save_table(frame,folder/"fits.csv")
            save_table(pd.DataFrame([{"confirmed":3}]),folder/"quality.csv")
            rows=pd.DataFrame(columns=[*KEY,"fit_images","reference_residual_px","prediction_error_px",
                                        "influence_3d_m","category"])
            save_table(rows,folder/"diagnostics.csv")
            save_table(pd.DataFrame(columns=[*KEY,"images_required","magnitude_2d_px"]),folder/"reference_residuals.csv")
        new_source=new/"source"/CHANGE_FILES[2]
        new_source.parent.mkdir(parents=True)
        copyfile(old/"source"/CHANGE_FILES[2],new_source)
        config=self.session.metadata | {"round_id":"round_new","created_at":"2026-12-04T01:00:00+00:00",
                                        "analysis_id":"new","selected":{"C01":"I_357 I_266"}}
        config["snapshot_hashes"] = {
            str(path.relative_to(new)): file_hash(path) for path in new.rglob("*") if path.is_file()
        }
        save_json(config,new/"snapshot.json")
        old_hash=file_hash(old/"snapshot.json")
        impact=compare_review_rounds(ReviewSession(self.root,new))
        self.assertEqual(len(impact["paired_round_comparison"]),1)
        self.assertTrue(impact["experimental_composition_changes"].composition_changed.all())
        self.assertEqual(file_hash(old/"snapshot.json"),old_hash)


if __name__=="__main__":
    unittest.main()
