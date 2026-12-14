-- Replace one-shot form schemas with ordered, descriptive workflow steps.

BEGIN;

ALTER TABLE declaration_qa.business_item_form_schemas
    ADD COLUMN IF NOT EXISTS steps JSONB NOT NULL DEFAULT '[]'::jsonb
    CHECK (jsonb_typeof(steps) = 'array');

-- Keep form submissions aligned with the canonical business types already
-- used by historical applications and the source-document seed data.
UPDATE declaration_qa.business_item_form_schemas AS schemas
SET biz_type = canonical.biz_type,
    updated_at = CURRENT_TIMESTAMP
FROM (
    VALUES
        ('disabled-veterans-centralized-support-v1', 'disabled_veterans_centralized_support_determination'),
        ('foreign-marriage-registration-v1', 'foreign_hmt_overseas_chinese_marriage_registration'),
        ('foreign-adoption-registration-v1', 'foreign_related_adoption_registration')
) AS canonical(schema_uid, biz_type)
WHERE schemas.schema_uid = canonical.schema_uid
  AND schemas.biz_type IS DISTINCT FROM canonical.biz_type;

-- Give any locally added schema a valid one-step workflow before applying the
-- curated plans below. Every step deliberately has a user-facing explanation.
UPDATE declaration_qa.business_item_form_schemas
SET steps = jsonb_build_array(
    jsonb_build_object(
        'id', 'application_details',
        'title', '申报信息',
        'description', '请填写本事项要求的申报信息，并按页面提示完成当前步骤。',
        'fields', fields
    )
)
WHERE steps = '[]'::jsonb;

WITH plans(schema_uid, plan) AS (
    VALUES
    (
        'residence-permit-v1',
        '[
          {"id":"applicant_identity","title":"申请人信息","description":"填写申请人的身份与联系方式，证件号码仅用于本次申报核验。","field_names":["applicant_name","id_number","contact_phone"]},
          {"id":"residence_details","title":"居住信息","description":"填写当前实际居住地址及对应的居住证明编号。","field_names":["residence_address","residence_proof_no"]}
        ]'::jsonb
    ),
    (
        'health-certificate-v1',
        '[
          {"id":"applicant_identity","title":"身份信息","description":"填写办证人员姓名和有效证件号码。","field_names":["applicant_name","id_number"]},
          {"id":"contact_employer","title":"联系与单位信息","description":"填写可接收办理通知的联系电话及当前从业单位。","field_names":["contact_phone","employer_name"]},
          {"id":"occupation_details","title":"从业类别","description":"选择实际从业类别，系统将据此匹配对应的健康检查要求。","field_names":["occupation_type"]}
        ]'::jsonb
    ),
    (
        'water-permit-v2',
        '[
          {"id":"applicant_contact","title":"申请主体与联系人","description":"填写申请单位或个人的主体信息，以及负责本次申报的联系人信息。","field_names":["applicant_name","credit_code","contact_name","contact_phone"]},
          {"id":"water_plan","title":"取水方案","description":"填写取水水源、预计年取水量和实际用途，数量请按立方米计。","field_names":["water_source","annual_water_volume","water_use"]},
          {"id":"application_materials","title":"申报材料","description":"按材料清单上传清晰、完整的电子文件；标为必传的材料缺一不可。","field_names":["application_materials"]}
        ]'::jsonb
    ),
    (
        'disabled-veterans-centralized-support-v1',
        '[
          {"id":"applicant_identity","title":"申请人信息","description":"填写申请人的身份、联系电话和户籍地址。","field_names":["applicant_name","id_number","contact_phone","household_address"]},
          {"id":"support_conditions","title":"供养条件","description":"选择残疾等级和申请集中供养的实际原因。","field_names":["disability_level","support_reason"]},
          {"id":"application_materials","title":"证明材料","description":"上传身份证、残疾军人证、户口簿和个人书面申请的清晰扫描件。","field_names":["application_materials"]}
        ]'::jsonb
    ),
    (
        'fire-accident-review-v1',
        '[
          {"id":"applicant_identity","title":"申请主体","description":"填写申请人类型、名称、证件号码及联系人信息。","field_names":["applicant_type","applicant_name","id_number_or_credit_code","contact_name","contact_phone"]},
          {"id":"determination_details","title":"原认定信息","description":"填写被申请人、原火灾事故认定书编号及送达日期。","field_names":["respondent_name","determination_number","determination_served_date"]},
          {"id":"review_statement","title":"复核请求","description":"完整说明复核请求、主要事实、理由和证据，并确认申请日期。","field_names":["review_request","review_facts_reasons_evidence","application_date"]}
        ]'::jsonb
    ),
    (
        'foreign-marriage-registration-v1',
        '[
          {"id":"mainland_party","title":"内地居民信息","description":"填写内地居民一方的姓名和身份证号码。","field_names":["mainland_party_name","mainland_party_id_number"]},
          {"id":"other_party","title":"另一方信息","description":"填写另一方姓名、身份类型、有效证件号码和联系电话。","field_names":["other_party_name","other_party_identity_type","other_party_document_number","contact_phone"]},
          {"id":"application_materials","title":"登记材料","description":"根据另一方身份类型上传对应证件、婚姻状况证明和双方合照。","field_names":["application_materials"]}
        ]'::jsonb
    ),
    (
        'foreign-adoption-registration-v1',
        '[
          {"id":"adopter_identity","title":"收养人信息","description":"填写收养人的姓名、护照号码、国籍和联系电话。","field_names":["adopter_name","adopter_passport_number","adopter_nationality","contact_phone"]},
          {"id":"adoption_details","title":"收养登记信息","description":"填写被收养人姓名和来华收养子女通知书编号。","field_names":["adoptee_name","china_adoption_notice_number"]},
          {"id":"application_materials","title":"登记材料","description":"上传护照、通知书、双方照片及送养人证件等登记材料。","field_names":["application_materials"]}
        ]'::jsonb
    ),
    (
        'high-risk-sports-event-permit-v1',
        '[
          {"id":"organizer_contact","title":"组织者信息","description":"填写赛事组织者主体、证件或信用代码以及联系人信息。","field_names":["organizer_name","credit_code_or_id_number","contact_name","contact_phone"]},
          {"id":"event_details","title":"赛事基本信息","description":"填写赛事名称、类别、举办时间地点和参赛规模。","field_names":["event_name","event_type","event_start_date","event_end_date","event_location","participant_scale"]},
          {"id":"organization_plan","title":"组织与参赛方案","description":"说明承办协办单位和参赛条件，确保与申报方案保持一致。","field_names":["co_organizers","participation_conditions"]},
          {"id":"application_materials","title":"许可材料","description":"上传申请书、人员资质、场地设施、安全方案及按情形要求的空域材料。","field_names":["application_materials"]}
        ]'::jsonb
    )
), resolved AS (
    SELECT
        schemas.id,
        jsonb_agg(
            jsonb_build_object(
                'id', step.value ->> 'id',
                'title', step.value ->> 'title',
                'description', step.value ->> 'description',
                'fields', COALESCE(
                    (
                        SELECT jsonb_agg(field.value ORDER BY field.ordinality)
                        FROM jsonb_array_elements(schemas.fields) WITH ORDINALITY AS field(value, ordinality)
                        WHERE field.value ->> 'name' IN (
                            SELECT jsonb_array_elements_text(step.value -> 'field_names')
                        )
                    ),
                    '[]'::jsonb
                )
            )
            ORDER BY step.ordinality
        ) AS steps
    FROM declaration_qa.business_item_form_schemas AS schemas
    JOIN plans ON plans.schema_uid = schemas.schema_uid
    CROSS JOIN LATERAL jsonb_array_elements(plans.plan) WITH ORDINALITY AS step(value, ordinality)
    GROUP BY schemas.id
)
UPDATE declaration_qa.business_item_form_schemas AS schemas
SET steps = resolved.steps,
    metadata = schemas.metadata || jsonb_build_object('form_protocol', 'multistep-v1'),
    updated_at = CURRENT_TIMESTAMP
FROM resolved
WHERE schemas.id = resolved.id;

ALTER TABLE declaration_qa.business_item_form_schemas
    DROP COLUMN fields;

COMMIT;
